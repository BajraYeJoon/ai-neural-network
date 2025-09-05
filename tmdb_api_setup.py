"""
TMDB API Setup Instructions

To use real movie data from TMDB API:

1. Go to https://www.themoviedb.org/
2. Create a free account
3. Go to Settings > API
4. Request an API key (it's free)
5. Replace 'YOUR_API_KEY_HERE' in movie_recommender_gui.py with your actual API key

Example API functions to add to the MovieRecommenderApp class:
"""

import requests

class TMDBApi:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://api.themoviedb.org/3"
        self.image_base_url = "https://image.tmdb.org/t/p/w500"
    
    def get_popular_movies(self, page=1):
        """Get popular movies from TMDB"""
        url = f"{self.base_url}/movie/popular"
        params = {
            'api_key': self.api_key,
            'page': page
        }
        response = requests.get(url, params=params)
        return response.json()
    
    def search_movies(self, query, page=1):
        """Search movies by title"""
        url = f"{self.base_url}/search/movie"
        params = {
            'api_key': self.api_key,
            'query': query,
            'page': page
        }
        response = requests.get(url, params=params)
        return response.json()
    
    def get_movie_details(self, movie_id):
        """Get detailed movie information"""
        url = f"{self.base_url}/movie/{movie_id}"
        params = {
            'api_key': self.api_key,
            'append_to_response': 'credits,keywords'
        }
        response = requests.get(url, params=params)
        return response.json()
    
    def get_movies_by_genre(self, genre_id, page=1):
        """Get movies by genre"""
        url = f"{self.base_url}/discover/movie"
        params = {
            'api_key': self.api_key,
            'with_genres': genre_id,
            'page': page,
            'sort_by': 'popularity.desc'
        }
        response = requests.get(url, params=params)
        return response.json()
    
    def get_genres(self):
        """Get list of movie genres"""
        url = f"{self.base_url}/genre/movie/list"
        params = {'api_key': self.api_key}
        response = requests.get(url, params=params)
        return response.json()

# Genre ID mapping for TMDB
GENRE_MAPPING = {
    'Action': 28,
    'Adventure': 12,
    'Animation': 16,
    'Comedy': 35,
    'Crime': 80,
    'Documentary': 99,
    'Drama': 18,
    'Family': 10751,
    'Fantasy': 14,
    'History': 36,
    'Horror': 27,
    'Music': 10402,
    'Mystery': 9648,
    'Romance': 10749,
    'Science Fiction': 878,
    'TV Movie': 10770,
    'Thriller': 53,
    'War': 10752,
    'Western': 37
}

# Mood to genre mapping
MOOD_TO_GENRES = {
    'Happy': [35, 10751, 16],  # Comedy, Family, Animation
    'Sad': [18, 10749],        # Drama, Romance
    'Exciting': [28, 12, 53],  # Action, Adventure, Thriller
    'Relaxing': [10751, 99],   # Family, Documentary
    'Scary': [27, 53],         # Horror, Thriller
    'Romantic': [10749, 35],   # Romance, Comedy
    'Adventurous': [12, 14, 878] # Adventure, Fantasy, Sci-Fi
}