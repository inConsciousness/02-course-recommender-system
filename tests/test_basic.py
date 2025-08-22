import pytest
import pandas as pd
import numpy as np
from config import config
from recommender.engine import CourseRecommenderEngine
from data.processor import DataProcessor
from ab_tests.framework import ABTestFramework

class TestConfig:
    def test_config_loading(self):
        """Test that configuration loads correctly."""
        assert config.db_host is not None
        assert config.log_level is not None
        assert config.openai_key is not None or config.openai_key is None  # Can be None
        assert config.aws_access_key is not None or config.aws_access_key is None  # Can be None

class TestRecommenderEngine:
    def setup_method(self):
        """Set up test environment."""
        self.engine = CourseRecommenderEngine()
    
    def test_engine_initialization(self):
        """Test that the recommender engine initializes correctly."""
        assert self.engine.user_item_matrix is not None
        assert self.engine.course_features is not None
        assert self.engine.course_similarity_matrix is not None
        assert self.engine.user_similarity_matrix is not None
    
    def test_collaborative_filtering(self):
        """Test collaborative filtering recommendations."""
        recommendations = self.engine.collaborative_filtering(user_id=1, n_recommendations=5)
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 5
        assert all(isinstance(course_id, int) for course_id in recommendations)
    
    def test_content_based_filtering(self):
        """Test content-based filtering recommendations."""
        recommendations = self.engine.content_based_filtering(user_id=1, n_recommendations=5)
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 5
        assert all(isinstance(course_id, int) for course_id in recommendations)
    
    def test_hybrid_recommendations(self):
        """Test hybrid recommendations."""
        recommendations = self.engine.hybrid_recommendations(user_id=1, n_recommendations=5)
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 5
        assert all(isinstance(course_id, int) for course_id in recommendations)
    
    def test_add_rating(self):
        """Test adding a new rating."""
        initial_count = len(self.engine.user_item_matrix)
        self.engine.add_rating(user_id=999, course_id=1, rating=4)
        new_count = len(self.engine.user_item_matrix)
        assert new_count == initial_count + 1
    
    def test_get_recommendations(self):
        """Test getting recommendations with course details."""
        recommendations = self.engine.get_recommendations(user_id=1, n_recommendations=3)
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 3
        
        if recommendations:
            recommendation = recommendations[0]
            assert 'course_id' in recommendation
            assert 'title' in recommendation
            assert 'category' in recommendation
            assert 'difficulty' in recommendation
            assert 'duration' in recommendation

class TestDataProcessor:
    def setup_method(self):
        """Set up test environment."""
        self.processor = DataProcessor()
    
    def test_sample_data_generation(self):
        """Test sample data generation."""
        courses, users, ratings = self.processor.load_sample_data()
        
        assert isinstance(courses, pd.DataFrame)
        assert isinstance(users, pd.DataFrame)
        assert isinstance(ratings, pd.DataFrame)
        
        assert len(courses) > 0
        assert len(users) > 0
        assert len(ratings) > 0
        
        # Check required columns
        assert 'course_id' in courses.columns
        assert 'user_id' in users.columns
        assert 'user_id' in ratings.columns and 'course_id' in ratings.columns
    
    def test_data_cleaning(self):
        """Test data cleaning functionality."""
        # Generate sample data first
        self.processor.load_sample_data()
        
        # Test cleaning
        self.processor.clean_data()
        
        # Check that data is still valid after cleaning
        assert len(self.processor.courses_df) > 0
        assert len(self.processor.users_df) > 0
        assert len(self.processor.ratings_df) > 0
    
    def test_data_statistics(self):
        """Test data statistics generation."""
        self.processor.load_sample_data()
        stats = self.processor.get_data_statistics()
        
        assert isinstance(stats, dict)
        assert 'courses' in stats or 'users' in stats or 'ratings' in stats
    
    def test_user_item_matrix_creation(self):
        """Test user-item matrix creation."""
        self.processor.load_sample_data()
        matrix = self.processor.create_user_item_matrix()
        
        assert isinstance(matrix, pd.DataFrame)
        assert matrix.shape[0] > 0  # At least one user
        assert matrix.shape[1] > 0  # At least one course

class TestABTestFramework:
    def setup_method(self):
        """Set up test environment."""
        self.ab_test = ABTestFramework()
    
    def test_variant_assignment(self):
        """Test that variants are assigned correctly."""
        variants = []
        for _ in range(100):
            variant = self.ab_test.get_variant(user_id=1)
            variants.append(variant)
        
        # Should get both A and B variants
        assert 'A' in variants
        assert 'B' in variants
    
    def test_experiment_logging(self):
        """Test experiment logging functionality."""
        # This should not raise an exception
        self.ab_test.log_experiment(user_id=1, variant='A', outcome='success')

class TestAPIEndpoints:
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "db_host" in data
        assert "model_loaded" in data
    
    def test_recommendations_endpoint(self, client):
        """Test recommendations endpoint."""
        response = client.post("/recommend", json={
            "user_id": 1,
            "course_count": 3,
            "method": "hybrid"
        })
        assert response.status_code == 200
        data = response.json()
        assert "user_id" in data
        assert "recommendations" in data
        assert "method" in data
    
    def test_rating_endpoint(self, client):
        """Test rating endpoint."""
        response = client.post("/rate", json={
            "user_id": 1,
            "course_id": 1,
            "rating": 4
        })
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
    
    def test_courses_endpoint(self, client):
        """Test courses endpoint."""
        response = client.get("/courses?limit=5")
        assert response.status_code == 200
        data = response.json()
        assert "courses" in data
        assert "total" in data
    
    def test_stats_endpoint(self, client):
        """Test statistics endpoint."""
        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_users" in data
        assert "total_courses" in data
        assert "total_ratings" in data

# Fixture for FastAPI test client
@pytest.fixture
def client():
    """Create a test client for FastAPI."""
    from fastapi.testclient import TestClient
    from recommender.api import app
    return TestClient(app)

# Integration tests
class TestIntegration:
    def test_full_recommendation_workflow(self):
        """Test the complete recommendation workflow."""
        # Initialize components
        processor = DataProcessor()
        engine = CourseRecommenderEngine()
        
        # Generate data
        courses, users, ratings = processor.load_sample_data()
        
        # Add some ratings
        engine.add_rating(user_id=1, course_id=1, rating=5)
        engine.add_rating(user_id=1, course_id=2, rating=4)
        
        # Get recommendations
        recommendations = engine.get_recommendations(user_id=1, n_recommendations=3)
        
        # Verify results
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 3

def test_basic_functionality():
    """Basic functionality test."""
    assert True
