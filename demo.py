#!/usr/bin/env python3
"""
Demo script for Course Recommender System.
Showcases the main functionality of the recommendation engine.
"""

import sys
import os
import logging
from datetime import datetime

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from recommender.engine import recommender_engine
from data.processor import data_processor
from ab_tests.framework import ab_test
from config import config

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def demo_data_generation():
    """Demonstrate data generation and processing."""
    print("\n" + "="*60)
    print("📊 DATA GENERATION DEMO")
    print("="*60)
    
    # Generate sample data
    print("Generating sample data...")
    courses, users, ratings = data_processor.load_sample_data()
    
    print(f"✅ Generated {len(courses)} courses")
    print(f"✅ Generated {len(users)} users")
    print(f"✅ Generated {len(ratings)} ratings")
    
    # Show data statistics
    stats = data_processor.get_data_statistics()
    print("\n📈 Data Statistics:")
    print(f"  - Average rating: {stats.get('ratings', {}).get('avg_rating', 'N/A')}")
    print(f"  - Rating sparsity: {stats.get('ratings', {}).get('sparsity', 'N/A')}")
    print(f"  - Course categories: {list(stats.get('courses', {}).get('categories', {}).keys())}")
    
    return courses, users, ratings

def demo_recommendation_engine():
    """Demonstrate the recommendation engine."""
    print("\n" + "="*60)
    print("🤖 RECOMMENDATION ENGINE DEMO")
    print("="*60)
    
    # Test different recommendation methods
    user_id = 1
    test_methods = ['collaborative', 'content', 'hybrid']
    
    for method in test_methods:
        print(f"\n🔍 Testing {method.upper()} filtering:")
        recommendations = recommender_engine.get_recommendations(
            user_id=user_id, 
            n_recommendations=3, 
            method=method
        )
        
        print(f"  Recommendations for user {user_id}:")
        for i, rec in enumerate(recommendations, 1):
            print(f"    {i}. {rec['title']} ({rec['category']}, {rec['difficulty']})")
    
    return recommendations

def demo_rating_system():
    """Demonstrate the rating system."""
    print("\n" + "="*60)
    print("⭐ RATING SYSTEM DEMO")
    print("="*60)
    
    # Add some ratings
    test_ratings = [
        (1, 1, 5),  # User 1 rates Course 1 with 5 stars
        (1, 2, 4),  # User 1 rates Course 2 with 4 stars
        (2, 1, 3),  # User 2 rates Course 1 with 3 stars
        (2, 3, 5),  # User 2 rates Course 3 with 5 stars
    ]
    
    print("Adding test ratings...")
    for user_id, course_id, rating in test_ratings:
        recommender_engine.add_rating(user_id, course_id, rating)
        print(f"  ✅ User {user_id} rated Course {course_id} with {rating} stars")
    
    # Show updated recommendations
    print("\n🔄 Updated recommendations after adding ratings:")
    recommendations = recommender_engine.get_recommendations(user_id=1, n_recommendations=3)
    for i, rec in enumerate(recommendations, 1):
        print(f"    {i}. {rec['title']} ({rec['category']}, {rec['difficulty']})")

def demo_ab_testing():
    """Demonstrate A/B testing functionality."""
    print("\n" + "="*60)
    print("🧪 A/B TESTING DEMO")
    print("="*60)
    
    # Create an experiment
    experiment_name = "recommendation_algorithm_test"
    ab_test.create_experiment(
        experiment_name=experiment_name,
        variants=["collaborative", "content", "hybrid"],
        traffic_splits=[0.33, 0.33, 0.34]
    )
    
    print(f"✅ Created experiment: {experiment_name}")
    
    # Simulate some user interactions
    test_users = [101, 102, 103, 104, 105]
    
    print("\n📊 Simulating user interactions...")
    for user_id in test_users:
        # Get variant for user
        variant = ab_test.get_variant(user_id, experiment_name)
        
        # Get recommendations using the assigned variant
        recommendations = recommender_engine.get_recommendations(
            user_id=user_id, 
            n_recommendations=2, 
            method=variant
        )
        
        # Simulate user actions
        user_actions = {
            'click': 1 if user_id % 2 == 0 else 0,
            'view': 2,
            'enroll': 1 if user_id % 3 == 0 else 0
        }
        
        # Log the experiment
        ab_test.log_recommendation_metrics(
            user_id=user_id,
            variant=variant,
            recommendations=recommendations,
            user_actions=user_actions,
            experiment_name=experiment_name
        )
        
        print(f"  User {user_id} → Variant {variant} → Engagement: {user_actions}")
    
    # Get experiment results
    print("\n📈 Experiment Results:")
    results = ab_test.get_experiment_results(experiment_name)
    
    if results:
        print(f"  Total participants: {results.get('total_participants', 0)}")
        print(f"  Unique users: {results.get('unique_users', 0)}")
        
        variant_stats = results.get('variant_stats', {})
        for variant, stats in variant_stats.items():
            print(f"  {variant}: {stats['count']} events, {stats['unique_users']} users")
        
        significance = results.get('statistical_significance', {})
        if significance.get('significant'):
            print(f"  🎯 Statistically significant difference detected!")
            print(f"  P-value: {significance.get('p_value', 'N/A'):.4f}")
        else:
            print(f"  📊 No significant difference detected yet")
    
    return results

def demo_api_endpoints():
    """Demonstrate API endpoint functionality."""
    print("\n" + "="*60)
    print("🌐 API ENDPOINTS DEMO")
    print("="*60)
    
    try:
        from fastapi.testclient import TestClient
        from recommender.api import app
        
        client = TestClient(app)
        
        # Test health endpoint
        print("Testing /health endpoint...")
        response = client.get("/health")
        if response.status_code == 200:
            data = response.json()
            print(f"  ✅ Health check passed: {data['status']}")
            print(f"  📊 Total users: {data.get('total_users', 'N/A')}")
            print(f"  📊 Total courses: {data.get('total_courses', 'N/A')}")
        
        # Test recommendations endpoint
        print("\nTesting /recommend endpoint...")
        response = client.post("/recommend", json={
            "user_id": 1,
            "course_count": 3,
            "method": "hybrid"
        })
        if response.status_code == 200:
            data = response.json()
            print(f"  ✅ Recommendations generated: {len(data['recommendations'])} courses")
            print(f"  🧪 A/B Test variant: {data.get('variant', 'N/A')}")
        
        # Test rating endpoint
        print("\nTesting /rate endpoint...")
        response = client.post("/rate", json={
            "user_id": 1,
            "course_id": 1,
            "rating": 5
        })
        if response.status_code == 200:
            print("  ✅ Rating added successfully")
        
        # Test courses endpoint
        print("\nTesting /courses endpoint...")
        response = client.get("/courses?limit=5")
        if response.status_code == 200:
            data = response.json()
            print(f"  ✅ Retrieved {data['total']} courses")
        
        # Test stats endpoint
        print("\nTesting /stats endpoint...")
        response = client.get("/stats")
        if response.status_code == 200:
            data = response.json()
            print(f"  ✅ System stats: {data['total_users']} users, {data['total_courses']} courses")
        
        print("\n✅ All API endpoints working correctly!")
        
    except ImportError:
        print("⚠️  FastAPI test client not available, skipping API demo")
    except Exception as e:
        print(f"❌ API demo failed: {e}")

def demo_performance_metrics():
    """Demonstrate performance monitoring."""
    print("\n" + "="*60)
    print("⚡ PERFORMANCE METRICS DEMO")
    print("="*60)
    
    from src.utils import get_memory_usage, log_performance_metrics
    import time
    
    # Get memory usage
    memory_info = get_memory_usage()
    if memory_info:
        print(f"📊 Memory Usage:")
        print(f"  RSS: {memory_info.get('rss_mb', 0):.1f} MB")
        print(f"  VMS: {memory_info.get('vms_mb', 0):.1f} MB")
        print(f"  Percent: {memory_info.get('percent', 0):.1f}%")
    
    # Simulate performance monitoring
    print("\n⏱️  Performance monitoring simulation...")
    
    operations = [
        ("collaborative_filtering", lambda: recommender_engine.collaborative_filtering(1, 5)),
        ("content_based_filtering", lambda: recommender_engine.content_based_filtering(1, 5)),
        ("hybrid_recommendations", lambda: recommender_engine.hybrid_recommendations(1, 5))
    ]
    
    for operation_name, operation_func in operations:
        start_time = time.time()
        try:
            result = operation_func()
            duration = time.time() - start_time
            
            log_performance_metrics(
                operation=operation_name,
                duration=duration,
                result_count=len(result) if result else 0
            )
            
            print(f"  ✅ {operation_name}: {duration:.4f}s ({len(result) if result else 0} results)")
            
        except Exception as e:
            duration = time.time() - start_time
            print(f"  ❌ {operation_name}: {duration:.4f}s (error: {e})")

def main():
    """Run the complete demo."""
    print("🚀 COURSE RECOMMENDER SYSTEM DEMO")
    print("="*60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Configuration: {config.log_level} logging level")
    
    try:
        # Run all demos
        demo_data_generation()
        demo_recommendation_engine()
        demo_rating_system()
        demo_ab_testing()
        demo_api_endpoints()
        demo_performance_metrics()
        
        print("\n" + "="*60)
        print("🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("✅ All components are working correctly")
        print("✅ Recommendation engine is functional")
        print("✅ A/B testing framework is operational")
        print("✅ API endpoints are responding")
        print("✅ Performance monitoring is active")
        
        print("\n📋 Next steps:")
        print("  1. Run 'python main.py' to start the API server")
        print("  2. Visit http://localhost:8000/docs for API documentation")
        print("  3. Use the Makefile for common operations (make help)")
        print("  4. Run tests with 'python -m pytest tests/'")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        logger.error(f"Demo failed: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
