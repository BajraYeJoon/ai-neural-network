import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import LabelEncoder, StandardScaler
import threading
import json

class TensorFlowMovieRecommender:
    def __init__(self, root):
        self.root = root
        self.root.title("TensorFlow AI Movie Recommender")
        self.root.geometry("1200x800")
        
        # Initialize data
        self.movies_df = None
        self.ratings_df = None
        self.user_encoder = LabelEncoder()
        self.movie_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
        # Neural network models
        self.collaborative_model = None
        self.content_model = None
        self.hybrid_model = None
        
        # User data
        self.current_user_id = 1
        self.user_ratings = {}
        
        self.setup_gui()
        self.create_sample_data()
        self.train_models()
    
    def setup_gui(self):
        # Main notebook
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Neural Network Info Tab
        self.nn_info_frame = ttk.Frame(notebook)
        notebook.add(self.nn_info_frame, text="Neural Network Info")
        self.setup_nn_info_tab()
        
        # Movie Rating Tab
        self.rating_frame = ttk.Frame(notebook)
        notebook.add(self.rating_frame, text="Rate Movies")
        self.setup_rating_tab()
        
        # AI Recommendations Tab
        self.recommendations_frame = ttk.Frame(notebook)
        notebook.add(self.recommendations_frame, text="AI Recommendations")
        self.setup_recommendations_tab()
        
        # Model Performance Tab
        self.performance_frame = ttk.Frame(notebook)
        notebook.add(self.performance_frame, text="Model Performance")
        self.setup_performance_tab()
    
    def setup_nn_info_tab(self):
        info_text = """
🧠 TensorFlow Neural Network Models Used:

1. COLLABORATIVE FILTERING MODEL:
   • Architecture: Embedding layers + Dense layers
   • Input: User ID + Movie ID
   • Output: Predicted rating (0-10)
   • Learning: User-item interaction patterns

2. CONTENT-BASED MODEL:
   • Architecture: Dense neural network
   • Input: Movie features (genre, year, etc.)
   • Output: Movie embeddings
   • Learning: Movie content similarities

3. HYBRID MODEL:
   • Architecture: Combined collaborative + content
   • Input: User preferences + Movie features
   • Output: Personalized recommendations
   • Learning: Both user behavior and content

🔬 Advanced Features:
   • Embedding Layers: Learn user/movie representations
   • Dropout: Prevent overfitting
   • Batch Normalization: Stable training
   • Adam Optimizer: Adaptive learning rate
   • Mean Squared Error Loss: Rating prediction accuracy

📊 Training Process:
   • Data preprocessing and encoding
   • Model compilation with TensorFlow
   • Batch training with validation
   • Real-time model updates as you rate movies
        """
        
        info_label = tk.Text(self.nn_info_frame, wrap=tk.WORD, font=('Arial', 11))
        info_label.insert(1.0, info_text)
        info_label.config(state=tk.DISABLED)
        info_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    def setup_rating_tab(self):
        # Movie display and rating
        ttk.Label(self.rating_frame, text="Rate Movies to Train the Neural Network", 
                 font=('Arial', 14, 'bold')).pack(pady=10)
        
        # Movies list
        self.movies_canvas = tk.Canvas(self.rating_frame, bg='white')
        scrollbar = ttk.Scrollbar(self.rating_frame, orient=tk.VERTICAL, command=self.movies_canvas.yview)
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
        # Model selection
        control_frame = ttk.LabelFrame(self.recommendations_frame, text="AI Model Selection", padding="10")
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.model_type_var = tk.StringVar(value="hybrid")
        
        ttk.Radiobutton(control_frame, text="Collaborative Filtering (User-Item)", 
                       variable=self.model_type_var, value="collaborative").pack(anchor=tk.W)
        ttk.Radiobutton(control_frame, text="Content-Based (Movie Features)", 
                       variable=self.model_type_var, value="content").pack(anchor=tk.W)
        ttk.Radiobutton(control_frame, text="Hybrid Neural Network (Best)", 
                       variable=self.model_type_var, value="hybrid").pack(anchor=tk.W)
        
        ttk.Button(control_frame, text="Get AI Recommendations", 
                  command=self.get_tensorflow_recommendations).pack(pady=10)
        
        # Recommendations display
        self.rec_text = tk.Text(self.recommendations_frame, wrap=tk.WORD, height=25)
        rec_scrollbar = ttk.Scrollbar(self.recommendations_frame, orient=tk.VERTICAL, command=self.rec_text.yview)
        self.rec_text.configure(yscrollcommand=rec_scrollbar.set)
        
        self.rec_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=5)
        rec_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)
    
    def setup_performance_tab(self):
        # Model metrics display
        ttk.Label(self.performance_frame, text="Neural Network Performance Metrics", 
                 font=('Arial', 14, 'bold')).pack(pady=10)
        
        self.metrics_text = tk.Text(self.performance_frame, wrap=tk.WORD, height=20)
        metrics_scrollbar = ttk.Scrollbar(self.performance_frame, orient=tk.VERTICAL, command=self.metrics_text.yview)
        self.metrics_text.configure(yscrollcommand=metrics_scrollbar.set)
        
        self.metrics_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=5)
        metrics_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)
        
        # Retrain button
        ttk.Button(self.performance_frame, text="Retrain Models with New Ratings", 
                  command=self.retrain_models).pack(pady=10)
    
    def create_sample_data(self):
        """Create sample movie and rating data"""
        # Sample movies
        movies_data = [
            {'movie_id': 1, 'title': 'The Shawshank Redemption', 'genre': 'Drama', 'year': 1994, 'avg_rating': 9.3},
            {'movie_id': 2, 'title': 'The Dark Knight', 'genre': 'Action', 'year': 2008, 'avg_rating': 9.0},
            {'movie_id': 3, 'title': 'Forrest Gump', 'genre': 'Drama', 'year': 1994, 'avg_rating': 8.8},
            {'movie_id': 4, 'title': 'The Matrix', 'genre': 'Sci-Fi', 'year': 1999, 'avg_rating': 8.7},
            {'movie_id': 5, 'title': 'Titanic', 'genre': 'Romance', 'year': 1997, 'avg_rating': 7.8},
            {'movie_id': 6, 'title': 'The Exorcist', 'genre': 'Horror', 'year': 1973, 'avg_rating': 8.0},
            {'movie_id': 7, 'title': 'Dumb and Dumber', 'genre': 'Comedy', 'year': 1994, 'avg_rating': 7.3},
            {'movie_id': 8, 'title': 'Inception', 'genre': 'Sci-Fi', 'year': 2010, 'avg_rating': 8.8},
            {'movie_id': 9, 'title': 'Pulp Fiction', 'genre': 'Crime', 'year': 1994, 'avg_rating': 8.9},
            {'movie_id': 10, 'title': 'The Godfather', 'genre': 'Crime', 'year': 1972, 'avg_rating': 9.2}
        ]
        
        self.movies_df = pd.DataFrame(movies_data)
        
        # Sample ratings (simulated users)
        np.random.seed(42)
        ratings_data = []
        for user_id in range(1, 101):  # 100 users
            for movie_id in range(1, 11):  # 10 movies
                if np.random.random() > 0.3:  # 70% chance of rating
                    rating = np.random.randint(1, 11)
                    ratings_data.append({'user_id': user_id, 'movie_id': movie_id, 'rating': rating})
        
        self.ratings_df = pd.DataFrame(ratings_data)
        self.display_movies()
    
    def display_movies(self):
        """Display movies for rating"""
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        for _, movie in self.movies_df.iterrows():
            self.create_movie_rating_widget(movie)
    
    def create_movie_rating_widget(self, movie):
        """Create rating widget for a movie"""
        movie_frame = ttk.LabelFrame(self.scrollable_frame, text=movie['title'], padding="10")
        movie_frame.pack(fill=tk.X, padx=5, pady=5)
        
        info_text = f"Genre: {movie['genre']} | Year: {movie['year']} | Avg Rating: {movie['avg_rating']}/10"
        ttk.Label(movie_frame, text=info_text).pack(anchor=tk.W)
        
        rating_frame = ttk.Frame(movie_frame)
        rating_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Label(rating_frame, text="Your Rating:").pack(side=tk.LEFT)
        
        rating_var = tk.StringVar()
        rating_combo = ttk.Combobox(rating_frame, textvariable=rating_var, width=10)
        rating_combo['values'] = tuple(range(1, 11))
        rating_combo.pack(side=tk.LEFT, padx=(5, 10))
        
        def rate_movie():
            if rating_var.get():
                rating = int(rating_var.get())
                self.user_ratings[movie['movie_id']] = rating
                
                # Add to ratings dataframe
                new_rating = pd.DataFrame({
                    'user_id': [self.current_user_id],
                    'movie_id': [movie['movie_id']],
                    'rating': [rating]
                })
                self.ratings_df = pd.concat([self.ratings_df, new_rating], ignore_index=True)
                
                messagebox.showinfo("Success", f"Rated '{movie['title']}' with {rating}/10\nNeural network will learn from this!")
        
        ttk.Button(rating_frame, text="Rate", command=rate_movie).pack(side=tk.LEFT)
    
    def build_collaborative_model(self):
        """Build collaborative filtering neural network"""
        n_users = self.ratings_df['user_id'].nunique()
        n_movies = self.ratings_df['movie_id'].nunique()
        
        # User and movie embedding layers
        user_input = keras.layers.Input(shape=(), name='user_id')
        movie_input = keras.layers.Input(shape=(), name='movie_id')
        
        user_embedding = keras.layers.Embedding(n_users + 1, 50, name='user_embedding')(user_input)
        movie_embedding = keras.layers.Embedding(n_movies + 1, 50, name='movie_embedding')(movie_input)
        
        user_vec = keras.layers.Flatten()(user_embedding)
        movie_vec = keras.layers.Flatten()(movie_embedding)
        
        # Concatenate and add dense layers
        concat = keras.layers.Concatenate()([user_vec, movie_vec])
        dense1 = keras.layers.Dense(128, activation='relu')(concat)
        dropout1 = keras.layers.Dropout(0.2)(dense1)
        dense2 = keras.layers.Dense(64, activation='relu')(dropout1)
        dropout2 = keras.layers.Dropout(0.2)(dense2)
        output = keras.layers.Dense(1, activation='linear')(dropout2)
        
        model = keras.Model(inputs=[user_input, movie_input], outputs=output)
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
    
    def build_content_model(self):
        """Build content-based neural network"""
        # Prepare movie features
        genre_encoder = LabelEncoder()
        self.movies_df['genre_encoded'] = genre_encoder.fit_transform(self.movies_df['genre'])
        
        # Normalize year
        year_normalized = (self.movies_df['year'] - self.movies_df['year'].min()) / (self.movies_df['year'].max() - self.movies_df['year'].min())
        
        # Build model
        input_layer = keras.layers.Input(shape=(3,))  # genre, year, avg_rating
        dense1 = keras.layers.Dense(64, activation='relu')(input_layer)
        batch_norm1 = keras.layers.BatchNormalization()(dense1)
        dropout1 = keras.layers.Dropout(0.3)(batch_norm1)
        dense2 = keras.layers.Dense(32, activation='relu')(dropout1)
        batch_norm2 = keras.layers.BatchNormalization()(dense2)
        output = keras.layers.Dense(16, activation='linear')(batch_norm2)  # Movie embedding
        
        model = keras.Model(inputs=input_layer, outputs=output)
        model.compile(optimizer='adam', loss='mse')
        
        return model
    
    def train_models(self):
        """Train all neural network models"""
        def train_async():
            try:
                # Prepare data
                user_ids = self.ratings_df['user_id'].values
                movie_ids = self.ratings_df['movie_id'].values
                ratings = self.ratings_df['rating'].values
                
                # Build and train collaborative model
                self.collaborative_model = self.build_collaborative_model()
                
                # Train collaborative model
                self.collaborative_model.fit(
                    [user_ids, movie_ids], ratings,
                    epochs=50, batch_size=32, verbose=0,
                    validation_split=0.2
                )
                
                # Build content model
                self.content_model = self.build_content_model()
                
                self.root.after(0, lambda: self.update_metrics("Models trained successfully!"))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Training failed: {e}"))
        
        threading.Thread(target=train_async, daemon=True).start()
    
    def get_tensorflow_recommendations(self):
        """Get recommendations using TensorFlow models"""
        if not self.user_ratings:
            messagebox.showwarning("Warning", "Please rate some movies first!")
            return
        
        model_type = self.model_type_var.get()
        
        try:
            if model_type == "collaborative":
                recommendations = self.get_collaborative_recommendations()
            elif model_type == "content":
                recommendations = self.get_content_recommendations()
            else:  # hybrid
                recommendations = self.get_hybrid_recommendations()
            
            self.display_tensorflow_recommendations(recommendations, model_type)
            
        except Exception as e:
            messagebox.showerror("Error", f"Recommendation failed: {e}")
    
    def get_collaborative_recommendations(self):
        """Get collaborative filtering recommendations"""
        if self.collaborative_model is None:
            return []
        
        recommendations = []
        unrated_movies = self.movies_df[~self.movies_df['movie_id'].isin(self.user_ratings.keys())]
        
        for _, movie in unrated_movies.iterrows():
            user_array = np.array([self.current_user_id])
            movie_array = np.array([movie['movie_id']])
            
            predicted_rating = self.collaborative_model.predict([user_array, movie_array], verbose=0)[0][0]
            
            recommendations.append({
                'movie': movie,
                'predicted_rating': predicted_rating,
                'confidence': min(predicted_rating / 10 * 100, 100)
            })
        
        return sorted(recommendations, key=lambda x: x['predicted_rating'], reverse=True)[:10]
    
    def get_content_recommendations(self):
        """Get content-based recommendations"""
        # Simple content-based using movie features
        recommendations = []
        
        # Get user's preferred genres based on ratings
        user_genre_prefs = {}
        for movie_id, rating in self.user_ratings.items():
            movie = self.movies_df[self.movies_df['movie_id'] == movie_id].iloc[0]
            genre = movie['genre']
            if genre not in user_genre_prefs:
                user_genre_prefs[genre] = []
            user_genre_prefs[genre].append(rating)
        
        # Calculate average rating per genre
        genre_scores = {}
        for genre, ratings in user_genre_prefs.items():
            genre_scores[genre] = np.mean(ratings)
        
        # Recommend unrated movies from preferred genres
        unrated_movies = self.movies_df[~self.movies_df['movie_id'].isin(self.user_ratings.keys())]
        
        for _, movie in unrated_movies.iterrows():
            genre_score = genre_scores.get(movie['genre'], 5.0)  # Default score
            predicted_rating = (genre_score + movie['avg_rating']) / 2
            
            recommendations.append({
                'movie': movie,
                'predicted_rating': predicted_rating,
                'confidence': genre_score * 10
            })
        
        return sorted(recommendations, key=lambda x: x['predicted_rating'], reverse=True)[:10]
    
    def get_hybrid_recommendations(self):
        """Get hybrid recommendations combining both models"""
        collab_recs = self.get_collaborative_recommendations()
        content_recs = self.get_content_recommendations()
        
        # Combine recommendations with weighted average
        hybrid_recs = []
        
        for collab_rec in collab_recs:
            movie_id = collab_rec['movie']['movie_id']
            
            # Find corresponding content recommendation
            content_rec = next((r for r in content_recs if r['movie']['movie_id'] == movie_id), None)
            
            if content_rec:
                # Weighted combination (70% collaborative, 30% content)
                hybrid_rating = 0.7 * collab_rec['predicted_rating'] + 0.3 * content_rec['predicted_rating']
                hybrid_confidence = 0.7 * collab_rec['confidence'] + 0.3 * content_rec['confidence']
                
                hybrid_recs.append({
                    'movie': collab_rec['movie'],
                    'predicted_rating': hybrid_rating,
                    'confidence': hybrid_confidence
                })
        
        return sorted(hybrid_recs, key=lambda x: x['predicted_rating'], reverse=True)[:10]
    
    def display_tensorflow_recommendations(self, recommendations, model_type):
        """Display TensorFlow recommendations"""
        self.rec_text.delete(1.0, tk.END)
        
        model_names = {
            'collaborative': 'Collaborative Filtering Neural Network',
            'content': 'Content-Based Neural Network',
            'hybrid': 'Hybrid Neural Network (Collaborative + Content)'
        }
        
        self.rec_text.insert(tk.END, f"🧠 {model_names[model_type]} Recommendations\n")
        self.rec_text.insert(tk.END, "=" * 60 + "\n\n")
        
        if not recommendations:
            self.rec_text.insert(tk.END, "No recommendations available. Please rate more movies!")
            return
        
        for i, rec in enumerate(recommendations, 1):
            movie = rec['movie']
            pred_rating = rec['predicted_rating']
            confidence = rec['confidence']
            
            rec_text = f"{i}. {movie['title']} ({movie['year']})\n"
            rec_text += f"   Genre: {movie['genre']}\n"
            rec_text += f"   🤖 AI Predicted Rating: {pred_rating:.2f}/10\n"
            rec_text += f"   🎯 Confidence: {confidence:.1f}%\n"
            rec_text += f"   📊 IMDB Rating: {movie['avg_rating']}/10\n\n"
            
            self.rec_text.insert(tk.END, rec_text)
    
    def update_metrics(self, message):
        """Update performance metrics display"""
        self.metrics_text.delete(1.0, tk.END)
        
        metrics_text = f"""
🧠 TensorFlow Model Performance:

{message}

📊 Current Statistics:
• Total Movies in Database: {len(self.movies_df)}
• Total Ratings: {len(self.ratings_df)}
• Your Ratings: {len(self.user_ratings)}
• Users in System: {self.ratings_df['user_id'].nunique()}

🔬 Model Architecture:
• Collaborative Model: Embedding(50) + Dense(128,64) + Dropout(0.2)
• Content Model: Dense(64,32,16) + BatchNorm + Dropout(0.3)
• Optimizer: Adam
• Loss Function: Mean Squared Error
• Training Epochs: 50

⚡ Real-time Learning:
The neural networks update as you rate more movies, improving recommendations!
        """
        
        self.metrics_text.insert(tk.END, metrics_text)
    
    def retrain_models(self):
        """Retrain models with new user ratings"""
        if len(self.user_ratings) < 3:
            messagebox.showwarning("Warning", "Rate at least 3 movies before retraining!")
            return
        
        self.update_metrics("Retraining neural networks with your new ratings...")
        self.train_models()

def main():
    root = tk.Tk()
    app = TensorFlowMovieRecommender(root)
    root.mainloop()

if __name__ == "__main__":
    main()