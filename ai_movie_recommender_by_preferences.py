import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import requests
import threading
from sklearn.preprocessing import LabelEncoder, StandardScaler

class AIMovieRecommenderByPreferences:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Movie Recommender - Genre + Mood + Country")
        self.root.geometry("1200x800")
        
        # TMDB API
        self.api_key = "8265bd1679663a7ea12ac168da84d2e8"
        self.base_url = "https://api.themoviedb.org/3"
        
        # Data storage
        self.movies_df = None
        self.genres_df = None
        self.countries_df = None
        
        # AI Model
        self.recommendation_model = None
        self.genre_encoder = LabelEncoder()
        self.country_encoder = LabelEncoder()
        self.mood_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
        # Mood mappings
        self.mood_to_genres = {
            'Happy': ['Comedy', 'Family', 'Animation', 'Musical'],
            'Sad': ['Drama', 'Romance', 'War'],
            'Exciting': ['Action', 'Adventure', 'Thriller', 'Crime'],
            'Scary': ['Horror', 'Thriller', 'Mystery'],
            'Romantic': ['Romance', 'Drama', 'Comedy'],
            'Relaxing': ['Documentary', 'Family', 'Music'],
            'Adventurous': ['Adventure', 'Action', 'Fantasy', 'Science Fiction'],
            'Inspiring': ['Biography', 'Drama', 'History', 'Documentary']
        }
        
        self.setup_gui()
        self.load_initial_data()
    
    def setup_gui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="🤖 AI Movie Recommender", font=('Arial', 16, 'bold'))
        title_label.pack(pady=(0, 20))
        
        # Preference selection frame
        pref_frame = ttk.LabelFrame(main_frame, text="Select Your Preferences", padding="15")
        pref_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Genre selection
        genre_frame = ttk.Frame(pref_frame)
        genre_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(genre_frame, text="🎭 Preferred Genres:", font=('Arial', 12, 'bold')).pack(anchor=tk.W)
        
        self.genre_vars = {}
        self.genre_checkboxes = ttk.Frame(genre_frame)
        self.genre_checkboxes.pack(fill=tk.X, pady=(5, 0))
        
        # Mood selection
        mood_frame = ttk.Frame(pref_frame)
        mood_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(mood_frame, text="😊 Current Mood:", font=('Arial', 12, 'bold')).pack(anchor=tk.W)
        self.mood_var = tk.StringVar()
        mood_combo = ttk.Combobox(mood_frame, textvariable=self.mood_var, width=20, font=('Arial', 11))
        mood_combo['values'] = list(self.mood_to_genres.keys())
        mood_combo.set('Happy')
        mood_combo.pack(anchor=tk.W, pady=(5, 0))
        
        # Country selection
        country_frame = ttk.Frame(pref_frame)
        country_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(country_frame, text="🌍 Preferred Countries:", font=('Arial', 12, 'bold')).pack(anchor=tk.W)
        
        self.country_vars = {}
        self.country_checkboxes = ttk.Frame(country_frame)
        self.country_checkboxes.pack(fill=tk.X, pady=(5, 0))
        
        # AI Model controls
        ai_frame = ttk.Frame(pref_frame)
        ai_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(ai_frame, text="🧠 Train AI Model", command=self.train_ai_model, 
                  style='Accent.TButton').pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(ai_frame, text="🎬 Get AI Recommendations", command=self.get_ai_recommendations,
                  style='Accent.TButton').pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(ai_frame, text="🔄 Load More Movies", command=self.load_more_movies).pack(side=tk.LEFT)
        
        # Status
        self.status_var = tk.StringVar()
        self.status_var.set("Loading movie data...")
        status_label = ttk.Label(pref_frame, textvariable=self.status_var, font=('Arial', 10))
        status_label.pack(pady=(10, 0))
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="🎯 AI Recommendations", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        # Results display
        self.results_text = tk.Text(results_frame, wrap=tk.WORD, font=('Arial', 10))
        results_scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=results_scrollbar.set)
        
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        results_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    
    def load_initial_data(self):
        """Load genres, countries, and sample movies from TMDB"""
        def load_data():
            try:
                # Load genres
                self.root.after(0, lambda: self.status_var.set("Loading genres from TMDB..."))
                self.load_genres()
                
                # Load countries
                self.root.after(0, lambda: self.status_var.set("Loading countries..."))
                self.load_countries()
                
                # Load sample movies
                self.root.after(0, lambda: self.status_var.set("Loading movies from TMDB..."))
                self.load_movies_data()
                
                self.root.after(0, lambda: self.status_var.set("Ready! Select preferences and train AI model."))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to load data: {e}"))
        
        threading.Thread(target=load_data, daemon=True).start()
    
    def load_genres(self):
        """Load movie genres from TMDB"""
        try:
            url = f"{self.base_url}/genre/movie/list"
            params = {'api_key': self.api_key}
            response = requests.get(url, params=params)
            
            if response.status_code == 200:
                data = response.json()
                self.genres_df = pd.DataFrame(data['genres'])
                
                # Create genre checkboxes
                self.root.after(0, self.create_genre_checkboxes)
            else:
                raise Exception(f"API Error: {response.status_code}")
                
        except Exception as e:
            print(f"Error loading genres: {e}")
            # Fallback to default genres
            default_genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi', 'Thriller', 'Adventure']
            self.genres_df = pd.DataFrame({'id': range(len(default_genres)), 'name': default_genres})
            self.root.after(0, self.create_genre_checkboxes)
    
    def create_genre_checkboxes(self):
        """Create genre selection checkboxes"""
        # Clear existing checkboxes
        for widget in self.genre_checkboxes.winfo_children():
            widget.destroy()
        
        # Create checkboxes in a grid
        row = 0
        col = 0
        for _, genre in self.genres_df.iterrows():
            var = tk.BooleanVar()
            self.genre_vars[genre['name']] = var
            
            cb = ttk.Checkbutton(self.genre_checkboxes, text=genre['name'], variable=var)
            cb.grid(row=row, column=col, sticky=tk.W, padx=(0, 15), pady=2)
            
            col += 1
            if col > 3:  # 4 columns
                col = 0
                row += 1
    
    def load_countries(self):
        """Load popular movie production countries"""
        # Popular movie production countries
        popular_countries = [
            'United States', 'United Kingdom', 'France', 'Germany', 'Japan',
            'South Korea', 'India', 'Italy', 'Spain', 'Canada',
            'Australia', 'China', 'Russia', 'Brazil', 'Mexico'
        ]
        
        self.countries_df = pd.DataFrame({'name': popular_countries})
        self.root.after(0, self.create_country_checkboxes)
    
    def create_country_checkboxes(self):
        """Create country selection checkboxes"""
        # Clear existing checkboxes
        for widget in self.country_checkboxes.winfo_children():
            widget.destroy()
        
        # Create checkboxes in a grid
        row = 0
        col = 0
        for _, country in self.countries_df.iterrows():
            var = tk.BooleanVar()
            self.country_vars[country['name']] = var
            
            cb = ttk.Checkbutton(self.country_checkboxes, text=country['name'], variable=var)
            cb.grid(row=row, column=col, sticky=tk.W, padx=(0, 15), pady=2)
            
            col += 1
            if col > 3:  # 4 columns
                col = 0
                row += 1
    
    def load_movies_data(self):
        """Load comprehensive movie data from TMDB"""
        try:
            movies_data = []
            
            # Load popular movies
            for page in range(1, 6):  # 5 pages = 100 movies
                url = f"{self.base_url}/movie/popular"
                params = {'api_key': self.api_key, 'page': page}
                response = requests.get(url, params=params)
                
                if response.status_code == 200:
                    data = response.json()
                    for movie in data['results']:
                        movie_details = self.get_movie_details(movie['id'])
                        if movie_details:
                            movies_data.append(movie_details)
                
                # Add some delay to avoid rate limiting
                import time
                time.sleep(0.1)
            
            # Load top rated movies
            for page in range(1, 3):  # 2 pages = 40 movies
                url = f"{self.base_url}/movie/top_rated"
                params = {'api_key': self.api_key, 'page': page}
                response = requests.get(url, params=params)
                
                if response.status_code == 200:
                    data = response.json()
                    for movie in data['results']:
                        movie_details = self.get_movie_details(movie['id'])
                        if movie_details:
                            movies_data.append(movie_details)
                
                time.sleep(0.1)
            
            # Remove duplicates
            unique_movies = {movie['id']: movie for movie in movies_data}.values()
            self.movies_df = pd.DataFrame(list(unique_movies))
            
        except Exception as e:
            print(f"Error loading movies: {e}")
            # Create fallback data
            self.create_fallback_movies()
    
    def get_movie_details(self, movie_id):
        """Get detailed movie information including production countries"""
        try:
            url = f"{self.base_url}/movie/{movie_id}"
            params = {'api_key': self.api_key}
            response = requests.get(url, params=params)
            
            if response.status_code == 200:
                movie = response.json()
                
                # Extract genres
                genres = [g['name'] for g in movie.get('genres', [])]
                
                # Extract production countries
                countries = [c['name'] for c in movie.get('production_countries', [])]
                
                # Determine mood based on genres
                mood = self.determine_mood_from_genres(genres)
                
                return {
                    'id': movie['id'],
                    'title': movie['title'],
                    'genres': genres,
                    'countries': countries,
                    'mood': mood,
                    'rating': movie.get('vote_average', 0),
                    'popularity': movie.get('popularity', 0),
                    'year': int(movie.get('release_date', '2000')[:4]) if movie.get('release_date') else 2000,
                    'overview': movie.get('overview', ''),
                    'runtime': movie.get('runtime', 0)
                }
        except:
            return None
    
    def determine_mood_from_genres(self, genres):
        """Determine mood based on movie genres"""
        mood_scores = {}
        
        for mood, mood_genres in self.mood_to_genres.items():
            score = sum(1 for genre in genres if genre in mood_genres)
            if score > 0:
                mood_scores[mood] = score
        
        if mood_scores:
            return max(mood_scores, key=mood_scores.get)
        return 'Happy'  # Default mood
    
    def create_fallback_movies(self):
        """Create fallback movie data if API fails"""
        fallback_movies = [
            {
                'id': 1, 'title': 'The Shawshank Redemption', 'genres': ['Drama'], 'countries': ['United States'],
                'mood': 'Inspiring', 'rating': 9.3, 'popularity': 80, 'year': 1994, 'runtime': 142,
                'overview': 'Two imprisoned men bond over years, finding solace and redemption.'
            },
            {
                'id': 2, 'title': 'The Dark Knight', 'genres': ['Action', 'Crime'], 'countries': ['United States'],
                'mood': 'Exciting', 'rating': 9.0, 'popularity': 85, 'year': 2008, 'runtime': 152,
                'overview': 'Batman faces the Joker in this thrilling superhero epic.'
            },
            {
                'id': 3, 'title': 'Spirited Away', 'genres': ['Animation', 'Family'], 'countries': ['Japan'],
                'mood': 'Happy', 'rating': 8.6, 'popularity': 70, 'year': 2001, 'runtime': 125,
                'overview': 'A young girl enters a magical world to save her parents.'
            },
            {
                'id': 4, 'title': 'Parasite', 'genres': ['Thriller', 'Drama'], 'countries': ['South Korea'],
                'mood': 'Exciting', 'rating': 8.5, 'popularity': 75, 'year': 2019, 'runtime': 132,
                'overview': 'A poor family infiltrates a wealthy household.'
            },
            {
                'id': 5, 'title': 'Amélie', 'genres': ['Romance', 'Comedy'], 'countries': ['France'],
                'mood': 'Romantic', 'rating': 8.3, 'popularity': 65, 'year': 2001, 'runtime': 122,
                'overview': 'A shy waitress decides to help others find happiness.'
            }
        ]
        
        self.movies_df = pd.DataFrame(fallback_movies)
    
    def train_ai_model(self):
        """Train TensorFlow AI model based on preferences"""
        if self.movies_df is None or self.movies_df.empty:
            messagebox.showwarning("Warning", "No movie data available!")
            return
        
        def train_model():
            try:
                self.root.after(0, lambda: self.status_var.set("Training AI model..."))
                
                # Prepare training data
                training_data = self.prepare_training_data()
                
                if training_data is None:
                    self.root.after(0, lambda: messagebox.showwarning("Warning", "Please select at least one preference!"))
                    return
                
                # Build and train model
                self.recommendation_model = self.build_recommendation_model()
                
                X_train, y_train = training_data
                
                # Train the model
                self.recommendation_model.fit(
                    X_train, y_train,
                    epochs=50,
                    batch_size=16,
                    verbose=0,
                    validation_split=0.2
                )
                
                self.root.after(0, lambda: self.status_var.set("AI model trained successfully! Ready for recommendations."))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Training failed: {e}"))
        
        threading.Thread(target=train_model, daemon=True).start()
    
    def prepare_training_data(self):
        """Prepare training data based on user preferences"""
        # Get selected preferences
        selected_genres = [genre for genre, var in self.genre_vars.items() if var.get()]
        selected_mood = self.mood_var.get()
        selected_countries = [country for country, var in self.country_vars.items() if var.get()]
        
        if not selected_genres and not selected_countries:
            return None
        
        # Create feature vectors for movies
        features = []
        scores = []
        
        for _, movie in self.movies_df.iterrows():
            # Genre matching score
            genre_score = sum(1 for genre in movie['genres'] if genre in selected_genres) / max(len(selected_genres), 1)
            
            # Mood matching score
            mood_score = 1.0 if movie['mood'] == selected_mood else 0.0
            
            # Country matching score
            country_score = 0.0
            if selected_countries:
                country_score = sum(1 for country in movie['countries'] if country in selected_countries) / max(len(selected_countries), 1)
            
            # Overall preference score
            preference_score = (genre_score * 0.4 + mood_score * 0.3 + country_score * 0.3)
            
            # Add movie quality factors
            quality_score = (movie['rating'] / 10.0) * 0.6 + (min(movie['popularity'] / 100, 1.0)) * 0.4
            
            # Final score
            final_score = preference_score * 0.7 + quality_score * 0.3
            
            # Feature vector: [genre_score, mood_score, country_score, rating, popularity, year, runtime]
            feature_vector = [
                genre_score,
                mood_score,
                country_score,
                movie['rating'] / 10.0,
                min(movie['popularity'] / 100, 1.0),
                (movie['year'] - 1900) / 100.0,  # Normalize year
                min(movie['runtime'] / 200, 1.0) if movie['runtime'] > 0 else 0.5  # Normalize runtime
            ]
            
            features.append(feature_vector)
            scores.append(final_score)
        
        return np.array(features), np.array(scores)
    
    def build_recommendation_model(self):
        """Build TensorFlow recommendation model"""
        model = keras.Sequential([
            keras.layers.Dense(128, activation='relu', input_shape=(7,)),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation='sigmoid')  # Output: recommendation score 0-1
        ])
        
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def get_ai_recommendations(self):
        """Get AI-powered movie recommendations"""
        if self.recommendation_model is None:
            messagebox.showwarning("Warning", "Please train the AI model first!")
            return
        
        try:
            # Get selected preferences
            selected_genres = [genre for genre, var in self.genre_vars.items() if var.get()]
            selected_mood = self.mood_var.get()
            selected_countries = [country for country, var in self.country_vars.items() if var.get()]
            
            if not selected_genres and not selected_countries:
                messagebox.showwarning("Warning", "Please select at least one preference!")
                return
            
            # Prepare features for all movies
            movie_features = []
            movie_info = []
            
            for _, movie in self.movies_df.iterrows():
                # Calculate feature scores
                genre_score = sum(1 for genre in movie['genres'] if genre in selected_genres) / max(len(selected_genres), 1)
                mood_score = 1.0 if movie['mood'] == selected_mood else 0.0
                country_score = 0.0
                if selected_countries:
                    country_score = sum(1 for country in movie['countries'] if country in selected_countries) / max(len(selected_countries), 1)
                
                feature_vector = [
                    genre_score,
                    mood_score,
                    country_score,
                    movie['rating'] / 10.0,
                    min(movie['popularity'] / 100, 1.0),
                    (movie['year'] - 1900) / 100.0,
                    min(movie['runtime'] / 200, 1.0) if movie['runtime'] > 0 else 0.5
                ]
                
                movie_features.append(feature_vector)
                movie_info.append(movie)
            
            # Get AI predictions
            predictions = self.recommendation_model.predict(np.array(movie_features), verbose=0)
            
            # Combine predictions with movie info
            recommendations = []
            for i, (movie, prediction) in enumerate(zip(movie_info, predictions)):
                recommendations.append({
                    'movie': movie,
                    'ai_score': float(prediction[0]),
                    'confidence': float(prediction[0]) * 100
                })
            
            # Sort by AI score
            recommendations.sort(key=lambda x: x['ai_score'], reverse=True)
            
            # Display recommendations
            self.display_ai_recommendations(recommendations[:15], selected_genres, selected_mood, selected_countries)
            
        except Exception as e:
            messagebox.showerror("Error", f"Recommendation failed: {e}")
    
    def display_ai_recommendations(self, recommendations, genres, mood, countries):
        """Display AI recommendations"""
        self.results_text.delete(1.0, tk.END)
        
        # Header
        self.results_text.insert(tk.END, "🤖 AI Movie Recommendations\n")
        self.results_text.insert(tk.END, "=" * 60 + "\n\n")
        
        # User preferences
        self.results_text.insert(tk.END, "📋 Your Preferences:\n")
        if genres:
            self.results_text.insert(tk.END, f"🎭 Genres: {', '.join(genres)}\n")
        self.results_text.insert(tk.END, f"😊 Mood: {mood}\n")
        if countries:
            self.results_text.insert(tk.END, f"🌍 Countries: {', '.join(countries)}\n")
        self.results_text.insert(tk.END, "\n" + "=" * 60 + "\n\n")
        
        # Recommendations
        for i, rec in enumerate(recommendations, 1):
            movie = rec['movie']
            ai_score = rec['ai_score']
            confidence = rec['confidence']
            
            self.results_text.insert(tk.END, f"{i}. {movie['title']} ({movie['year']})\n")
            self.results_text.insert(tk.END, f"   🤖 AI Match Score: {ai_score:.3f} ({confidence:.1f}% confidence)\n")
            self.results_text.insert(tk.END, f"   🎭 Genres: {', '.join(movie['genres'])}\n")
            self.results_text.insert(tk.END, f"   🌍 Countries: {', '.join(movie['countries'])}\n")
            self.results_text.insert(tk.END, f"   😊 Mood: {movie['mood']}\n")
            self.results_text.insert(tk.END, f"   ⭐ Rating: {movie['rating']}/10\n")
            self.results_text.insert(tk.END, f"   🔥 Popularity: {movie['popularity']:.1f}\n")
            if movie['runtime'] > 0:
                self.results_text.insert(tk.END, f"   ⏱️ Runtime: {movie['runtime']} minutes\n")
            
            if movie['overview']:
                overview = movie['overview'][:150] + "..." if len(movie['overview']) > 150 else movie['overview']
                self.results_text.insert(tk.END, f"   📝 Plot: {overview}\n")
            
            self.results_text.insert(tk.END, "\n")
    
    def load_more_movies(self):
        """Load more movies from different categories"""
        def load_data():
            try:
                self.root.after(0, lambda: self.status_var.set("Loading more movies..."))
                
                # Load movies from different genres
                genre_ids = [28, 35, 18, 27, 10749, 878, 53]  # Action, Comedy, Drama, Horror, Romance, Sci-Fi, Thriller
                
                for genre_id in genre_ids:
                    url = f"{self.base_url}/discover/movie"
                    params = {
                        'api_key': self.api_key,
                        'with_genres': genre_id,
                        'sort_by': 'popularity.desc'
                    }
                    response = requests.get(url, params=params)
                    
                    if response.status_code == 200:
                        data = response.json()
                        for movie in data['results'][:5]:  # 5 movies per genre
                            movie_details = self.get_movie_details(movie['id'])
                            if movie_details:
                                # Add to existing dataframe
                                new_movie_df = pd.DataFrame([movie_details])
                                self.movies_df = pd.concat([self.movies_df, new_movie_df], ignore_index=True)
                    
                    import time
                    time.sleep(0.1)
                
                # Remove duplicates
                self.movies_df = self.movies_df.drop_duplicates(subset=['id'])
                
                self.root.after(0, lambda: self.status_var.set(f"Loaded {len(self.movies_df)} movies total. Ready for training!"))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to load more movies: {e}"))
        
        threading.Thread(target=load_data, daemon=True).start()

def main():
    root = tk.Tk()
    app = AIMovieRecommenderByPreferences(root)
    root.mainloop()

if __name__ == "__main__":
    main()