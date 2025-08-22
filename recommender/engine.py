"""
Core recommendation engine for the course recommender system.
Implements hybrid collaborative filtering and content-based filtering.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
import logging
from typing import List, Dict, Tuple, Optional
import pickle
import os
from config import config

logger = logging.getLogger(__name__)

class CourseRecommenderEngine:
    """Hybrid recommendation engine combining collaborative and content-based filtering."""
    
    def __init__(self):
        self.user_item_matrix = None
        self.course_features = None
        self.user_features = None
        self.course_similarity_matrix = None
        self.user_similarity_matrix = None
        self.model_path = config.model_path
        self._load_or_initialize_models()
    
    def _load_or_initialize_models(self):
        """Load existing models or initialize new ones."""
        try:
            if os.path.exists(os.path.join(self.model_path, "recommender_model.pkl")):
                self._load_models()
                logger.info("Loaded existing recommendation models")
            else:
                self._initialize_models()
                logger.info("Initialized new recommendation models")
        except Exception as e:
            logger.error(f"Error loading/initializing models: {e}")
            self._initialize_models()
    
    def _initialize_models(self):
        """Initialize empty models and matrices."""
        # Create sample data for demonstration
        # Generate unique user-course pairs
        user_ids = []
        course_ids = []
        ratings = []
        
        # Create 500 unique user-course interactions
        for _ in range(500):
            user_id = np.random.randint(1, 101)
            course_id = np.random.randint(1, 51)
            # Ensure unique pairs
            while (user_id, course_id) in zip(user_ids, course_ids):
                user_id = np.random.randint(1, 101)
                course_id = np.random.randint(1, 51)
            
            user_ids.append(user_id)
            course_ids.append(course_id)
            ratings.append(np.random.randint(1, 6))
        
        self.user_item_matrix = pd.DataFrame({
            'user_id': user_ids,
            'course_id': course_ids,
            'rating': ratings
        })
        
        self.course_features = pd.DataFrame({
            'course_id': range(1, 51),
            'title': [f'Course {i}' for i in range(1, 51)],
            'category': np.random.choice(['Programming', 'Data Science', 'Business', 'Design'], 50),
            'difficulty': np.random.choice(['Beginner', 'Intermediate', 'Advanced'], 50),
            'duration': np.random.randint(1, 21, 50)
        })
        
        self._compute_similarity_matrices()
    
    def _compute_similarity_matrices(self):
        """Compute similarity matrices for courses and users."""
        # Course similarity based on features
        tfidf = TfidfVectorizer(max_features=100, stop_words='english')
        course_text = self.course_features['title'] + ' ' + self.course_features['category']
        course_tfidf = tfidf.fit_transform(course_text)
        self.course_similarity_matrix = cosine_similarity(course_tfidf)
        
        # User similarity based on ratings
        user_item_pivot = self.user_item_matrix.pivot(
            index='user_id', columns='course_id', values='rating'
        ).fillna(0)
        self.user_similarity_matrix = cosine_similarity(user_item_pivot)
    
    def _load_models(self):
        """Load saved models from disk."""
        try:
            with open(os.path.join(self.model_path, "recommender_model.pkl"), 'rb') as f:
                data = pickle.load(f)
                self.user_item_matrix = data['user_item_matrix']
                self.course_features = data['course_features']
                self.course_similarity_matrix = data['course_similarity_matrix']
                self.user_similarity_matrix = data['user_similarity_matrix']
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            self._initialize_models()
    
    def _save_models(self):
        """Save models to disk."""
        try:
            os.makedirs(self.model_path, exist_ok=True)
            data = {
                'user_item_matrix': self.user_item_matrix,
                'course_features': self.course_features,
                'course_similarity_matrix': self.course_similarity_matrix,
                'user_similarity_matrix': self.user_similarity_matrix
            }
            with open(os.path.join(self.model_path, "recommender_model.pkl"), 'wb') as f:
                pickle.dump(data, f)
            logger.info("Models saved successfully")
        except Exception as e:
            logger.error(f"Error saving models: {e}")
    
    def collaborative_filtering(self, user_id: int, n_recommendations: int = 5) -> List[int]:
        """Generate recommendations using collaborative filtering."""
        try:
            # Find similar users
            user_idx = user_id - 1  # Assuming user IDs start from 1
            if user_idx >= len(self.user_similarity_matrix):
                return self._get_popular_courses(n_recommendations)
            
            similar_users = np.argsort(self.user_similarity_matrix[user_idx])[::-1][1:11]
            
            # Get courses rated by similar users
            user_item_pivot = self.user_item_matrix.pivot(
                index='user_id', columns='course_id', values='rating'
            ).fillna(0)
            
            # Calculate weighted average ratings
            recommendations = []
            for course_id in range(1, 51):
                if user_item_pivot.loc[user_id, course_id] == 0:  # User hasn't rated this course
                    weighted_sum = 0
                    similarity_sum = 0
                    for similar_user in similar_users:
                        similar_user_id = similar_user + 1
                        if similar_user_id in user_item_pivot.index:
                            rating = user_item_pivot.loc[similar_user_id, course_id]
                            similarity = self.user_similarity_matrix[user_idx, similar_user]
                            weighted_sum += rating * similarity
                            similarity_sum += similarity
                    
                    if similarity_sum > 0:
                        predicted_rating = weighted_sum / similarity_sum
                        recommendations.append((course_id, predicted_rating))
            
            # Sort by predicted rating and return top N
            recommendations.sort(key=lambda x: x[1], reverse=True)
            return [course_id for course_id, _ in recommendations[:n_recommendations]]
            
        except Exception as e:
            logger.error(f"Error in collaborative filtering: {e}")
            return self._get_popular_courses(n_recommendations)
    
    def content_based_filtering(self, user_id: int, n_recommendations: int = 5) -> List[int]:
        """Generate recommendations using content-based filtering."""
        try:
            # Get user's rated courses
            user_ratings = self.user_item_matrix[self.user_item_matrix['user_id'] == user_id]
            
            if user_ratings.empty:
                return self._get_popular_courses(n_recommendations)
            
            # Calculate user profile based on rated courses
            user_profile = np.zeros(len(self.course_similarity_matrix))
            for _, rating in user_ratings.iterrows():
                course_idx = rating['course_id'] - 1
                if course_idx < len(user_profile):
                    user_profile[course_idx] = rating['rating']
            
            # Calculate similarity between user profile and all courses
            course_scores = np.dot(self.course_similarity_matrix, user_profile)
            
            # Get top recommendations (excluding already rated courses)
            rated_courses = set(user_ratings['course_id'])
            recommendations = []
            for course_id in range(1, 51):
                if course_id not in rated_courses:
                    score = course_scores[course_id - 1]
                    recommendations.append((course_id, score))
            
            recommendations.sort(key=lambda x: x[1], reverse=True)
            return [course_id for course_id, _ in recommendations[:n_recommendations]]
            
        except Exception as e:
            logger.error(f"Error in content-based filtering: {e}")
            return self._get_popular_courses(n_recommendations)
    
    def hybrid_recommendations(self, user_id: int, n_recommendations: int = 5) -> List[int]:
        """Generate hybrid recommendations combining both approaches."""
        try:
            # Get recommendations from both methods
            cf_recommendations = self.collaborative_filtering(user_id, n_recommendations)
            cb_recommendations = self.content_based_filtering(user_id, n_recommendations)
            
            # Combine and rank recommendations
            all_recommendations = {}
            
            # Weight collaborative filtering more heavily
            for i, course_id in enumerate(cf_recommendations):
                all_recommendations[course_id] = all_recommendations.get(course_id, 0) + (n_recommendations - i) * 0.7
            
            for i, course_id in enumerate(cb_recommendations):
                all_recommendations[course_id] = all_recommendations.get(course_id, 0) + (n_recommendations - i) * 0.3
            
            # Sort by combined score
            sorted_recommendations = sorted(all_recommendations.items(), key=lambda x: x[1], reverse=True)
            return [course_id for course_id, _ in sorted_recommendations[:n_recommendations]]
            
        except Exception as e:
            logger.error(f"Error in hybrid recommendations: {e}")
            return self._get_popular_courses(n_recommendations)
    
    def _get_popular_courses(self, n_recommendations: int) -> List[int]:
        """Get most popular courses as fallback."""
        course_counts = self.user_item_matrix['course_id'].value_counts()
        return course_counts.head(n_recommendations).index.tolist()
    
    def add_rating(self, user_id: int, course_id: int, rating: int):
        """Add a new user rating to the system."""
        try:
            # Add new rating
            new_rating = pd.DataFrame({
                'user_id': [user_id],
                'course_id': [course_id],
                'rating': [rating]
            })
            self.user_item_matrix = pd.concat([self.user_item_matrix, new_rating], ignore_index=True)
            
            # Recompute similarity matrices
            self._compute_similarity_matrices()
            
            # Save updated models
            self._save_models()
            
            logger.info(f"Added rating: User {user_id}, Course {course_id}, Rating {rating}")
            
        except Exception as e:
            logger.error(f"Error adding rating: {e}")
    
    def get_recommendations(self, user_id: int, n_recommendations: int = 5, method: str = 'hybrid') -> List[Dict]:
        """Get course recommendations for a user."""
        try:
            if method == 'collaborative':
                course_ids = self.collaborative_filtering(user_id, n_recommendations)
            elif method == 'content':
                course_ids = self.content_based_filtering(user_id, n_recommendations)
            else:
                course_ids = self.hybrid_recommendations(user_id, n_recommendations)
            
            # Get course details
            recommendations = []
            for course_id in course_ids:
                course_info = self.course_features[self.course_features['course_id'] == course_id]
                if not course_info.empty:
                    recommendations.append({
                        'course_id': int(course_id),
                        'title': course_info.iloc[0]['title'],
                        'category': course_info.iloc[0]['category'],
                        'difficulty': course_info.iloc[0]['difficulty'],
                        'duration': int(course_info.iloc[0]['duration'])
                    })
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Error getting recommendations: {e}")
            return []

# Global instance
recommender_engine = CourseRecommenderEngine()
