import tkinter as tk
from tkinter import ttk, messagebox
import requests
import json
from PIL import Image, ImageTk
import io
import threading
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class MovieRecommenderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Movie Recommender")
        self.root.geometry("1200x800")
        
        # TMDB API configuration
        self.api_key = "833929b1167e79e2652caa41a399319c"  # You'll need to get this from TMDB
        self.base_url = "https://api.themoviedb.org/3"
        self.image_base_url = "https://image.tmdb.org/t/p/w500"
        
        # Movie data storage
        self.movies_data = []
        self.user_ratings = {}
        self.vectorizer = TfidfVectorizer(stop_words='english')
        
        self.setup_gui()
        self.load_popular_movies()
    
    def setup_gui(self):
        # Main notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 1: Movie Discovery
        self.discovery_frame = ttk.Frame(notebook)
        notebook.add(self.discovery_frame, text="Discover Movies")
        self.setup_discovery_tab()
        
        # Tab 2: Recommendations
        self.recommendations_frame = ttk.Frame(notebook)
        notebook.add(self.recommendations_frame, text="Get Recommendations")
        self.setup_recommendations_tab()
        
        # Tab 3: My Ratings
        self.ratings_frame = ttk.Frame(notebook)
        notebook.add(self.ratings_frame, text="My Ratings")
        self.setup_ratings_tab()
    
    def setup_discovery_tab(self):
        # Search and filter controls
        control_frame = ttk.LabelFrame(self.discovery_frame, text="Search & Filter", padding="10")
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Search bar
        search_frame = ttk.Frame(control_frame)
        search_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(search_frame, text="Search:").pack(side=tk.LEFT)
        self.search_var = tk.StringVar()
        search_entry = ttk.Entry(search_frame, textvariable=self.search_var, width=30)
        search_entry.pack(side=tk.LEFT, padx=(5, 10))
        
        ttk.Button(search_frame, text="Search", command=self.search_movies).pack(side=tk.LEFT)
        
        # Filters
        filter_frame = ttk.Frame(control_frame)
        filter_frame.pack(fill=tk.X)
        
        # Genre filter
        ttk.Label(filter_frame, text="Genre:").pack(side=tk.LEFT)
        self.genre_var = tk.StringVar()
        genre_combo = ttk.Combobox(filter_frame, textvariable=self.genre_var, width=15)
        genre_combo['values'] = ('All', 'Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi', 'Thriller')
        genre_combo.set('All')
        genre_combo.pack(side=tk.LEFT, padx=(5, 15))
        
        # Mood filter
        ttk.Label(filter_frame, text="Mood:").pack(side=tk.LEFT)
        self.mood_var = tk.StringVar()
        mood_combo = ttk.Combobox(filter_frame, textvariable=self.mood_var, width=15)
        mood_combo['values'] = ('Any', 'Happy', 'Sad', 'Exciting', 'Relaxing', 'Scary', 'Romantic')
        mood_combo.set('Any')
        mood_combo.pack(side=tk.LEFT, padx=(5, 15))
        
        ttk.Button(filter_frame, text="Apply Filters", command=self.apply_filters).pack(side=tk.LEFT)
        
        # Movies display area
        self.movies_canvas = tk.Canvas(self.discovery_frame, bg='white')
        scrollbar = ttk.Scrollbar(self.discovery_frame, orient=tk.VERTICAL, command=self.movies_canvas.yview)
        self.scrollable_frame = ttk.Frame(self.movies_canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.movies_canvas.configure(scrollregion=self.movies_canvas.bbox("all"))
        )
        
        self.movies_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.movies_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.movies_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=5)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)
    
    def setup_recommendations_tab(self):
        # Recommendation controls
        control_frame = ttk.LabelFrame(self.recommendations_frame, text="Get AI Recommendations", padding="10")
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Recommendation type
        ttk.Label(control_frame, text="Recommendation Type:").pack(anchor=tk.W)
        self.rec_type_var = tk.StringVar(value="similar")
        
        rec_frame = ttk.Frame(control_frame)
        rec_frame.pack(fill=tk.X, pady=5)
        
        ttk.Radiobutton(rec_frame, text="Similar to my ratings", variable=self.rec_type_var, value="similar").pack(side=tk.LEFT)
        ttk.Radiobutton(rec_frame, text="Popular trending", variable=self.rec_type_var, value="popular").pack(side=tk.LEFT, padx=(20, 0))
        ttk.Radiobutton(rec_frame, text="Mood-based", variable=self.rec_type_var, value="mood").pack(side=tk.LEFT, padx=(20, 0))
        
        # Mood selection for mood-based recommendations
        mood_frame = ttk.Frame(control_frame)
        mood_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(mood_frame, text="Current Mood:").pack(side=tk.LEFT)
        self.rec_mood_var = tk.StringVar()
        rec_mood_combo = ttk.Combobox(mood_frame, textvariable=self.rec_mood_var, width=15)
        rec_mood_combo['values'] = ('Happy', 'Sad', 'Exciting', 'Relaxing', 'Scary', 'Romantic', 'Adventurous')
        rec_mood_combo.set('Happy')
        rec_mood_combo.pack(side=tk.LEFT, padx=(5, 15))
        
        ttk.Button(mood_frame, text="Get Recommendations", command=self.get_recommendations).pack(side=tk.LEFT)
        
        # Recommendations display
        self.rec_text = tk.Text(self.recommendations_frame, wrap=tk.WORD, height=25)
        rec_scrollbar = ttk.Scrollbar(self.recommendations_frame, orient=tk.VERTICAL, command=self.rec_text.yview)
        self.rec_text.configure(yscrollcommand=rec_scrollbar.set)
        
        self.rec_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=5)
        rec_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)
    
    def setup_ratings_tab(self):
        # My ratings display
        ttk.Label(self.ratings_frame, text="Your Movie Ratings", font=('Arial', 14, 'bold')).pack(pady=10)
        
        # Ratings list
        self.ratings_tree = ttk.Treeview(self.ratings_frame, columns=('Movie', 'Rating', 'Genre'), show='headings', height=20)
        self.ratings_tree.heading('Movie', text='Movie Title')
        self.ratings_tree.heading('Rating', text='Your Rating')
        self.ratings_tree.heading('Genre', text='Genre')
        
        self.ratings_tree.column('Movie', width=400)
        self.ratings_tree.column('Rating', width=100)
        self.ratings_tree.column('Genre', width=200)
        
        ratings_scrollbar = ttk.Scrollbar(self.ratings_frame, orient=tk.VERTICAL, command=self.ratings_tree.yview)
        self.ratings_tree.configure(yscrollcommand=ratings_scrollbar.set)
        
        self.ratings_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=5)
        ratings_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)
        
        # Clear ratings button
        ttk.Button(self.ratings_frame, text="Clear All Ratings", command=self.clear_ratings).pack(pady=10)
    
    def load_popular_movies(self):
        """Load popular movies from TMDB API"""
        def fetch_movies():
            try:
                # For demo purposes, we'll use a mock dataset since API key is needed
                self.create_mock_movies()
                self.root.after(0, self.display_movies)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load movies: {e}")
        
        threading.Thread(target=fetch_movies, daemon=True).start()
    
    def create_mock_movies(self):
        """Create mock movie data for demonstration"""
        self.movies_data = [
            {
                'id': 1, 'title': 'The Shawshank Redemption', 'genre': 'Drama',
                'overview': 'Two imprisoned men bond over years, finding solace and redemption.',
                'rating': 9.3, 'year': 1994, 'mood': 'Inspiring'
            },
            {
                'id': 2, 'title': 'The Dark Knight', 'genre': 'Action',
                'overview': 'Batman faces the Joker in this thrilling superhero epic.',
                'rating': 9.0, 'year': 2008, 'mood': 'Exciting'
            },
            {
                'id': 3, 'title': 'Forrest Gump', 'genre': 'Drama',
                'overview': 'Life story of a simple man who witnesses historical events.',
                'rating': 8.8, 'year': 1994, 'mood': 'Happy'
            },
            {
                'id': 4, 'title': 'The Matrix', 'genre': 'Sci-Fi',
                'overview': 'A hacker discovers reality is a computer simulation.',
                'rating': 8.7, 'year': 1999, 'mood': 'Exciting'
            },
            {
                'id': 5, 'title': 'Titanic', 'genre': 'Romance',
                'overview': 'A love story aboard the doomed ship.',
                'rating': 7.8, 'year': 1997, 'mood': 'Romantic'
            },
            {
                'id': 6, 'title': 'The Exorcist', 'genre': 'Horror',
                'overview': 'A young girl becomes possessed by demons.',
                'rating': 8.0, 'year': 1973, 'mood': 'Scary'
            },
            {
                'id': 7, 'title': 'Dumb and Dumber', 'genre': 'Comedy',
                'overview': 'Two friends go on a cross-country trip.',
                'rating': 7.3, 'year': 1994, 'mood': 'Happy'
            },
            {
                'id': 8, 'title': 'Inception', 'genre': 'Sci-Fi',
                'overview': 'A thief enters dreams to plant ideas.',
                'rating': 8.8, 'year': 2010, 'mood': 'Exciting'
            }
        ]
    
    def display_movies(self):
        """Display movies in the GUI"""
        # Clear existing widgets
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        for i, movie in enumerate(self.movies_data):
            self.create_movie_widget(movie, i)
    
    def create_movie_widget(self, movie, row):
        """Create a widget for displaying a single movie"""
        movie_frame = ttk.LabelFrame(self.scrollable_frame, text=movie['title'], padding="10")
        movie_frame.grid(row=row, column=0, sticky=(tk.W, tk.E), padx=5, pady=5)
        
        # Movie info
        info_text = f"Genre: {movie['genre']} | Year: {movie['year']} | Rating: {movie['rating']}/10\n"
        info_text += f"Mood: {movie['mood']}\n\n{movie['overview']}"
        
        info_label = tk.Label(movie_frame, text=info_text, wraplength=400, justify=tk.LEFT)
        info_label.pack(anchor=tk.W)
        
        # Rating controls
        rating_frame = ttk.Frame(movie_frame)
        rating_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Label(rating_frame, text="Your Rating:").pack(side=tk.LEFT)
        
        rating_var = tk.StringVar()
        rating_combo = ttk.Combobox(rating_frame, textvariable=rating_var, width=10)
        rating_combo['values'] = ('1', '2', '3', '4', '5', '6', '7', '8', '9', '10')
        rating_combo.pack(side=tk.LEFT, padx=(5, 10))
        
        def rate_movie():
            if rating_var.get():
                self.user_ratings[movie['id']] = {
                    'title': movie['title'],
                    'rating': int(rating_var.get()),
                    'genre': movie['genre'],
                    'movie_data': movie
                }
                self.update_ratings_display()
                messagebox.showinfo("Success", f"Rated '{movie['title']}' with {rating_var.get()}/10")
        
        ttk.Button(rating_frame, text="Rate", command=rate_movie).pack(side=tk.LEFT)
    
    def search_movies(self):
        """Search movies by title"""
        query = self.search_var.get().lower()
        if query:
            filtered_movies = [m for m in self.movies_data if query in m['title'].lower()]
            self.display_filtered_movies(filtered_movies)
    
    def apply_filters(self):
        """Apply genre and mood filters"""
        genre = self.genre_var.get()
        mood = self.mood_var.get()
        
        filtered_movies = self.movies_data.copy()
        
        if genre != 'All':
            filtered_movies = [m for m in filtered_movies if m['genre'] == genre]
        
        if mood != 'Any':
            filtered_movies = [m for m in filtered_movies if m['mood'] == mood]
        
        self.display_filtered_movies(filtered_movies)
    
    def display_filtered_movies(self, movies):
        """Display filtered movie list"""
        # Clear existing widgets
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        for i, movie in enumerate(movies):
            self.create_movie_widget(movie, i)
    
    def get_recommendations(self):
        """Generate AI-powered movie recommendations"""
        rec_type = self.rec_type_var.get()
        
        if rec_type == "similar" and not self.user_ratings:
            messagebox.showwarning("Warning", "Please rate some movies first to get personalized recommendations!")
            return
        
        recommendations = []
        
        if rec_type == "similar":
            recommendations = self.get_similar_recommendations()
        elif rec_type == "popular":
            recommendations = self.get_popular_recommendations()
        elif rec_type == "mood":
            recommendations = self.get_mood_recommendations()
        
        self.display_recommendations(recommendations)
    
    def get_similar_recommendations(self):
        """Get recommendations based on user ratings using content-based filtering"""
        if not self.user_ratings:
            return []
        
        # Get user's highly rated movies (rating >= 7)
        liked_movies = [r['movie_data'] for r in self.user_ratings.values() if r['rating'] >= 7]
        
        if not liked_movies:
            return self.get_popular_recommendations()
        
        # Create feature vectors based on genre and overview
        all_movies = self.movies_data.copy()
        movie_features = []
        
        for movie in all_movies:
            features = f"{movie['genre']} {movie['overview']} {movie['mood']}"
            movie_features.append(features)
        
        # Calculate similarity
        tfidf_matrix = self.vectorizer.fit_transform(movie_features)
        
        recommendations = []
        rated_movie_ids = set(self.user_ratings.keys())
        
        for liked_movie in liked_movies:
            liked_idx = next(i for i, m in enumerate(all_movies) if m['id'] == liked_movie['id'])
            similarities = cosine_similarity(tfidf_matrix[liked_idx:liked_idx+1], tfidf_matrix).flatten()
            
            similar_indices = similarities.argsort()[-6:-1][::-1]  # Top 5 similar movies
            
            for idx in similar_indices:
                movie = all_movies[idx]
                if movie['id'] not in rated_movie_ids:
                    score = similarities[idx] * 100
                    recommendations.append((movie, score, "Content-based similarity"))
        
        # Remove duplicates and sort by score
        seen = set()
        unique_recs = []
        for rec in recommendations:
            if rec[0]['id'] not in seen:
                seen.add(rec[0]['id'])
                unique_recs.append(rec)
        
        return sorted(unique_recs, key=lambda x: x[1], reverse=True)[:10]
    
    def get_popular_recommendations(self):
        """Get popular movie recommendations"""
        rated_movie_ids = set(self.user_ratings.keys())
        popular_movies = [m for m in self.movies_data if m['id'] not in rated_movie_ids]
        popular_movies.sort(key=lambda x: x['rating'], reverse=True)
        
        return [(movie, movie['rating'] * 10, "High IMDB rating") for movie in popular_movies[:10]]
    
    def get_mood_recommendations(self):
        """Get mood-based recommendations"""
        selected_mood = self.rec_mood_var.get()
        rated_movie_ids = set(self.user_ratings.keys())
        
        mood_movies = [m for m in self.movies_data 
                      if m['mood'] == selected_mood and m['id'] not in rated_movie_ids]
        mood_movies.sort(key=lambda x: x['rating'], reverse=True)
        
        return [(movie, movie['rating'] * 10, f"Matches '{selected_mood}' mood") 
                for movie in mood_movies[:10]]
    
    def display_recommendations(self, recommendations):
        """Display recommendations in the text widget"""
        self.rec_text.delete(1.0, tk.END)
        
        if not recommendations:
            self.rec_text.insert(tk.END, "No recommendations found. Try rating some movies first!")
            return
        
        self.rec_text.insert(tk.END, "🎬 AI Movie Recommendations\n")
        self.rec_text.insert(tk.END, "=" * 50 + "\n\n")
        
        for i, (movie, score, reason) in enumerate(recommendations, 1):
            rec_text = f"{i}. {movie['title']} ({movie['year']})\n"
            rec_text += f"   Genre: {movie['genre']} | Rating: {movie['rating']}/10\n"
            rec_text += f"   Mood: {movie['mood']}\n"
            rec_text += f"   Match Score: {score:.1f}% | Reason: {reason}\n"
            rec_text += f"   Plot: {movie['overview']}\n\n"
            
            self.rec_text.insert(tk.END, rec_text)
    
    def update_ratings_display(self):
        """Update the ratings tab display"""
        # Clear existing items
        for item in self.ratings_tree.get_children():
            self.ratings_tree.delete(item)
        
        # Add current ratings
        for rating_data in self.user_ratings.values():
            self.ratings_tree.insert('', tk.END, values=(
                rating_data['title'],
                f"{rating_data['rating']}/10",
                rating_data['genre']
            ))
    
    def clear_ratings(self):
        """Clear all user ratings"""
        if messagebox.askyesno("Confirm", "Are you sure you want to clear all ratings?"):
            self.user_ratings.clear()
            self.update_ratings_display()

def main():
    root = tk.Tk()
    app = MovieRecommenderApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()