"""
Data processing utilities for the course recommender system.
Handles data loading, cleaning, and preprocessing.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
import os
from config import config

logger = logging.getLogger(__name__)

class DataProcessor:
    """Data processing class for course recommender system."""
    
    def __init__(self, data_path: str = "data/"):
        self.data_path = data_path
        self.courses_df = None
        self.users_df = None
        self.ratings_df = None
        
    def load_sample_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generate sample data for demonstration."""
        logger.info("Generating sample data...")
        
        # Generate sample courses
        categories = ['Programming', 'Data Science', 'Business', 'Design', 'Marketing', 'Finance']
        difficulties = ['Beginner', 'Intermediate', 'Advanced']
        
        courses_data = []
        for i in range(1, 101):
            courses_data.append({
                'course_id': i,
                'title': f'Course {i}: {np.random.choice(categories)} Fundamentals',
                'description': f'Learn the fundamentals of {np.random.choice(categories)}',
                'category': np.random.choice(categories),
                'difficulty': np.random.choice(difficulties),
                'duration': np.random.randint(1, 21),
                'price': np.random.randint(10, 200),
                'instructor': f'Instructor {np.random.randint(1, 21)}',
                'rating': round(np.random.uniform(3.5, 5.0), 1),
                'enrollment_count': np.random.randint(100, 10000)
            })
        
        self.courses_df = pd.DataFrame(courses_data)
        
        # Generate sample users
        users_data = []
        for i in range(1, 1001):
            users_data.append({
                'user_id': i,
                'name': f'User {i}',
                'email': f'user{i}@example.com',
                'age': np.random.randint(18, 65),
                'country': np.random.choice(['USA', 'UK', 'Canada', 'Australia', 'Germany']),
                'interests': np.random.choice(categories, size=np.random.randint(1, 4), replace=False).tolist(),
                'skill_level': np.random.choice(difficulties),
                'join_date': pd.Timestamp.now() - pd.Timedelta(days=np.random.randint(1, 365))
            })
        
        self.users_df = pd.DataFrame(users_data)
        
        # Generate sample ratings
        ratings_data = []
        for _ in range(5000):
            user_id = np.random.randint(1, 1001)
            course_id = np.random.randint(1, 101)
            rating = np.random.randint(1, 6)
            timestamp = pd.Timestamp.now() - pd.Timedelta(days=np.random.randint(1, 365))
            
            ratings_data.append({
                'user_id': user_id,
                'course_id': course_id,
                'rating': rating,
                'timestamp': timestamp,
                'review': f'Review for course {course_id} by user {user_id}'
            })
        
        self.ratings_df = pd.DataFrame(ratings_data)
        
        # Remove duplicate ratings
        self.ratings_df = self.ratings_df.drop_duplicates(subset=['user_id', 'course_id'])
        
        logger.info(f"Generated {len(self.courses_df)} courses, {len(self.users_df)} users, {len(self.ratings_df)} ratings")
        
        return self.courses_df, self.users_df, self.ratings_df
    
    def load_data_from_files(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load data from CSV files."""
        try:
            courses_file = os.path.join(self.data_path, "courses.csv")
            users_file = os.path.join(self.data_path, "users.csv")
            ratings_file = os.path.join(self.data_path, "ratings.csv")
            
            if os.path.exists(courses_file):
                self.courses_df = pd.read_csv(courses_file)
                logger.info(f"Loaded {len(self.courses_df)} courses from {courses_file}")
            else:
                logger.warning(f"Courses file not found: {courses_file}")
                self.courses_df = pd.DataFrame()
            
            if os.path.exists(users_file):
                self.users_df = pd.read_csv(users_file)
                logger.info(f"Loaded {len(self.users_df)} users from {users_file}")
            else:
                logger.warning(f"Users file not found: {users_file}")
                self.users_df = pd.DataFrame()
            
            if os.path.exists(ratings_file):
                self.ratings_df = pd.read_csv(ratings_file)
                logger.info(f"Loaded {len(self.ratings_df)} ratings from {ratings_file}")
            else:
                logger.warning(f"Ratings file not found: {ratings_file}")
                self.ratings_df = pd.DataFrame()
            
            return self.courses_df, self.users_df, self.ratings_df
            
        except Exception as e:
            logger.error(f"Error loading data from files: {e}")
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    
    def save_data_to_files(self):
        """Save data to CSV files."""
        try:
            os.makedirs(self.data_path, exist_ok=True)
            
            if self.courses_df is not None and not self.courses_df.empty:
                courses_file = os.path.join(self.data_path, "courses.csv")
                self.courses_df.to_csv(courses_file, index=False)
                logger.info(f"Saved {len(self.courses_df)} courses to {courses_file}")
            
            if self.users_df is not None and not self.users_df.empty:
                users_file = os.path.join(self.data_path, "users.csv")
                self.users_df.to_csv(users_file, index=False)
                logger.info(f"Saved {len(self.users_df)} users to {users_file}")
            
            if self.ratings_df is not None and not self.ratings_df.empty:
                ratings_file = os.path.join(self.data_path, "ratings.csv")
                self.ratings_df.to_csv(ratings_file, index=False)
                logger.info(f"Saved {len(self.ratings_df)} ratings to {ratings_file}")
                
        except Exception as e:
            logger.error(f"Error saving data to files: {e}")
    
    def clean_data(self):
        """Clean and preprocess the data."""
        logger.info("Cleaning data...")
        
        # Clean courses data
        if self.courses_df is not None and not self.courses_df.empty:
            # Remove duplicates
            self.courses_df = self.courses_df.drop_duplicates(subset=['course_id'])
            
            # Fill missing values
            self.courses_df['description'] = self.courses_df['description'].fillna('No description available')
            self.courses_df['rating'] = self.courses_df['rating'].fillna(0.0)
            self.courses_df['enrollment_count'] = self.courses_df['enrollment_count'].fillna(0)
            
            # Ensure rating is between 0 and 5
            self.courses_df['rating'] = self.courses_df['rating'].clip(0, 5)
            
            logger.info(f"Cleaned courses data: {len(self.courses_df)} courses")
        
        # Clean users data
        if self.users_df is not None and not self.users_df.empty:
            # Remove duplicates
            self.users_df = self.users_df.drop_duplicates(subset=['user_id'])
            
            # Fill missing values
            self.users_df['age'] = self.users_df['age'].fillna(25)
            self.users_df['country'] = self.users_df['country'].fillna('Unknown')
            self.users_df['interests'] = self.users_df['interests'].fillna('[]')
            
            # Ensure age is reasonable
            self.users_df['age'] = self.users_df['age'].clip(13, 100)
            
            logger.info(f"Cleaned users data: {len(self.users_df)} users")
        
        # Clean ratings data
        if self.ratings_df is not None and not self.ratings_df.empty:
            # Remove duplicates
            self.ratings_df = self.ratings_df.drop_duplicates(subset=['user_id', 'course_id'])
            
            # Ensure rating is between 1 and 5
            self.ratings_df = self.ratings_df[self.ratings_df['rating'].between(1, 5)]
            
            # Remove ratings for non-existent courses/users
            if self.courses_df is not None and not self.courses_df.empty:
                valid_courses = set(self.courses_df['course_id'])
                self.ratings_df = self.ratings_df[self.ratings_df['course_id'].isin(valid_courses)]
            
            if self.users_df is not None and not self.users_df.empty:
                valid_users = set(self.users_df['user_id'])
                self.ratings_df = self.ratings_df[self.ratings_df['user_id'].isin(valid_users)]
            
            logger.info(f"Cleaned ratings data: {len(self.ratings_df)} ratings")
    
    def get_data_statistics(self) -> Dict:
        """Get statistics about the data."""
        stats = {}
        
        if self.courses_df is not None and not self.courses_df.empty:
            stats['courses'] = {
                'total': len(self.courses_df),
                'categories': self.courses_df['category'].value_counts().to_dict(),
                'difficulties': self.courses_df['difficulty'].value_counts().to_dict(),
                'avg_rating': round(self.courses_df['rating'].mean(), 2),
                'avg_duration': round(self.courses_df['duration'].mean(), 1)
            }
        
        if self.users_df is not None and not self.users_df.empty:
            stats['users'] = {
                'total': len(self.users_df),
                'countries': self.users_df['country'].value_counts().to_dict(),
                'avg_age': round(self.users_df['age'].mean(), 1),
                'skill_levels': self.users_df['skill_level'].value_counts().to_dict()
            }
        
        if self.ratings_df is not None and not self.ratings_df.empty:
            stats['ratings'] = {
                'total': len(self.ratings_df),
                'rating_distribution': self.ratings_df['rating'].value_counts().sort_index().to_dict(),
                'avg_rating': round(self.ratings_df['rating'].mean(), 2),
                'sparsity': round(1 - len(self.ratings_df) / (len(self.users_df) * len(self.courses_df)), 3) if self.users_df is not None and self.courses_df is not None else 0
            }
        
        return stats
    
    def create_user_item_matrix(self) -> pd.DataFrame:
        """Create user-item matrix for collaborative filtering."""
        if self.ratings_df is None or self.ratings_df.empty:
            logger.warning("No ratings data available")
            return pd.DataFrame()
        
        # Create pivot table
        user_item_matrix = self.ratings_df.pivot(
            index='user_id',
            columns='course_id',
            values='rating'
        ).fillna(0)
        
        logger.info(f"Created user-item matrix: {user_item_matrix.shape}")
        return user_item_matrix
    
    def get_popular_courses(self, n: int = 10) -> pd.DataFrame:
        """Get the most popular courses based on enrollment count."""
        if self.courses_df is None or self.courses_df.empty:
            return pd.DataFrame()
        
        return self.courses_df.nlargest(n, 'enrollment_count')[['course_id', 'title', 'category', 'enrollment_count', 'rating']]
    
    def get_highly_rated_courses(self, n: int = 10, min_ratings: int = 10) -> pd.DataFrame:
        """Get the highest rated courses with minimum number of ratings."""
        if self.courses_df is None or self.courses_df.empty:
            return pd.DataFrame()
        
        # Calculate average rating and count for each course
        if self.ratings_df is not None and not self.ratings_df.empty:
            course_stats = self.ratings_df.groupby('course_id').agg({
                'rating': ['mean', 'count']
            }).reset_index()
            course_stats.columns = ['course_id', 'avg_rating', 'rating_count']
            
            # Filter by minimum ratings
            course_stats = course_stats[course_stats['rating_count'] >= min_ratings]
            
            # Merge with course information
            result = course_stats.merge(self.courses_df, on='course_id')
            
            # Sort by average rating and return top N
            return result.nlargest(n, 'avg_rating')[['course_id', 'title', 'category', 'avg_rating', 'rating_count']]
        
        return pd.DataFrame()

# Global instance
data_processor = DataProcessor()
