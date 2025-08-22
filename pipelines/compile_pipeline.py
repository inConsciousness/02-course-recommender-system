"""
Kubeflow Pipeline for Course Recommender System.
Defines the ML pipeline for training and deploying recommendation models.
"""

import kfp
from kfp import dsl
from kfp.components import create_component_from_func
import yaml
import logging
from config import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.log_level))
logger = logging.getLogger(__name__)

@dsl.component(
    packages_to_install=['pandas', 'numpy', 'scikit-learn', 'pyyaml']
)
def load_and_preprocess_data():
    """Load and preprocess data for training."""
    import pandas as pd
    import numpy as np
    from data.processor import DataProcessor
    
    logger.info("Loading and preprocessing data...")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Load sample data (in production, this would load from database/files)
    courses, users, ratings = processor.load_sample_data()
    
    # Clean data
    processor.clean_data()
    
    # Save processed data
    processor.save_data_to_files()
    
    # Get statistics
    stats = processor.get_data_statistics()
    logger.info(f"Data statistics: {stats}")
    
    return {
        'courses_count': len(courses),
        'users_count': len(users),
        'ratings_count': len(ratings)
    }

@dsl.component(
    packages_to_install=['pandas', 'numpy', 'scikit-learn', 'joblib']
)
def train_collaborative_filtering_model(courses_count: int, users_count: int, ratings_count: int):
    """Train collaborative filtering model."""
    import pandas as pd
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.decomposition import NMF
    import joblib
    import os
    
    logger.info("Training collaborative filtering model...")
    
    # Load processed data
    from data.processor import DataProcessor
    processor = DataProcessor()
    processor.load_data_from_files()
    
    # Create user-item matrix
    user_item_matrix = processor.create_user_item_matrix()
    
    # Train NMF model for collaborative filtering
    n_components = min(50, min(user_item_matrix.shape))
    nmf_model = NMF(n_components=n_components, random_state=42)
    
    # Fit the model
    user_features = nmf_model.fit_transform(user_item_matrix)
    item_features = nmf_model.components_
    
    # Save model
    os.makedirs(config.model_path, exist_ok=True)
    model_path = os.path.join(config.model_path, "collaborative_filtering_model.pkl")
    joblib.dump(nmf_model, model_path)
    
    logger.info(f"Collaborative filtering model saved to {model_path}")
    
    return {
        'model_path': model_path,
        'n_components': n_components,
        'reconstruction_error': nmf_model.reconstruction_err_
    }

@dsl.component(
    packages_to_install=['pandas', 'numpy', 'scikit-learn', 'joblib']
)
def train_content_based_model(courses_count: int, users_count: int, ratings_count: int):
    """Train content-based filtering model."""
    import pandas as pd
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import joblib
    import os
    
    logger.info("Training content-based filtering model...")
    
    # Load processed data
    from data.processor import DataProcessor
    processor = DataProcessor()
    processor.load_data_from_files()
    
    # Create course features
    courses_df = processor.courses_df
    course_text = courses_df['title'] + ' ' + courses_df['category'] + ' ' + courses_df['description'].fillna('')
    
    # Train TF-IDF vectorizer
    tfidf = TfidfVectorizer(max_features=100, stop_words='english')
    course_tfidf = tfidf.fit_transform(course_text)
    
    # Calculate similarity matrix
    similarity_matrix = cosine_similarity(course_tfidf)
    
    # Save model and similarity matrix
    os.makedirs(config.model_path, exist_ok=True)
    tfidf_path = os.path.join(config.model_path, "content_based_tfidf.pkl")
    similarity_path = os.path.join(config.model_path, "content_similarity_matrix.pkl")
    
    joblib.dump(tfidf, tfidf_path)
    joblib.dump(similarity_matrix, similarity_path)
    
    logger.info(f"Content-based model saved to {tfidf_path}")
    
    return {
        'tfidf_path': tfidf_path,
        'similarity_path': similarity_path,
        'n_features': course_tfidf.shape[1]
    }

@dsl.component(
    packages_to_install=['pandas', 'numpy', 'scikit-learn', 'joblib']
)
def evaluate_models(cf_model_path: str, cb_tfidf_path: str, cb_similarity_path: str):
    """Evaluate the trained models."""
    import pandas as pd
    import numpy as np
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    import joblib
    
    logger.info("Evaluating models...")
    
    # Load processed data
    from data.processor import DataProcessor
    processor = DataProcessor()
    processor.load_data_from_files()
    
    # Create test set (simple split for demonstration)
    ratings_df = processor.ratings_df
    test_size = int(0.2 * len(ratings_df))
    test_ratings = ratings_df.sample(n=test_size, random_state=42)
    
    # Load models
    cf_model = joblib.load(cf_model_path)
    tfidf = joblib.load(cb_tfidf_path)
    similarity_matrix = joblib.load(cb_similarity_path)
    
    # Simple evaluation metrics
    metrics = {
        'test_size': len(test_ratings),
        'total_ratings': len(ratings_df),
        'sparsity': 1 - len(ratings_df) / (len(processor.users_df) * len(processor.courses_df)),
        'avg_rating': ratings_df['rating'].mean(),
        'rating_std': ratings_df['rating'].std()
    }
    
    logger.info(f"Model evaluation metrics: {metrics}")
    
    return metrics

@dsl.component(
    packages_to_install=['pandas', 'numpy', 'scikit-learn', 'joblib']
)
def deploy_model(cf_model_path: str, cb_tfidf_path: str, cb_similarity_path: str, metrics: dict):
    """Deploy the trained models."""
    import os
    import shutil
    from datetime import datetime
    
    logger.info("Deploying models...")
    
    # Create deployment directory
    deployment_dir = os.path.join(config.model_path, "deployed")
    os.makedirs(deployment_dir, exist_ok=True)
    
    # Copy models to deployment directory
    deployed_cf_path = os.path.join(deployment_dir, "collaborative_filtering_model.pkl")
    deployed_cb_tfidf_path = os.path.join(deployment_dir, "content_based_tfidf.pkl")
    deployed_cb_similarity_path = os.path.join(deployment_dir, "content_similarity_matrix.pkl")
    
    shutil.copy2(cf_model_path, deployed_cf_path)
    shutil.copy2(cb_tfidf_path, deployed_cb_tfidf_path)
    shutil.copy2(cb_similarity_path, deployed_cb_similarity_path)
    
    # Create deployment metadata
    deployment_info = {
        'deployment_time': datetime.now().isoformat(),
        'model_paths': {
            'collaborative_filtering': deployed_cf_path,
            'content_based_tfidf': deployed_cb_tfidf_path,
            'content_based_similarity': deployed_cb_similarity_path
        },
        'metrics': metrics,
        'version': '1.0.0'
    }
    
    # Save deployment info
    import json
    deployment_info_path = os.path.join(deployment_dir, "deployment_info.json")
    with open(deployment_info_path, 'w') as f:
        json.dump(deployment_info, f, indent=2)
    
    logger.info(f"Models deployed to {deployment_dir}")
    
    return {
        'deployment_dir': deployment_dir,
        'deployment_info_path': deployment_info_path
    }

@dsl.pipeline(
    name="course-recommender-pipeline",
    description="ML pipeline for training and deploying course recommendation models"
)
def recommender_pipeline():
    """Main pipeline for course recommender system."""
    
    # Step 1: Load and preprocess data
    data_task = load_and_preprocess_data()
    
    # Step 2: Train collaborative filtering model
    cf_task = train_collaborative_filtering_model(
        courses_count=data_task.outputs['courses_count'],
        users_count=data_task.outputs['users_count'],
        ratings_count=data_task.outputs['ratings_count']
    )
    
    # Step 3: Train content-based model
    cb_task = train_content_based_model(
        courses_count=data_task.outputs['courses_count'],
        users_count=data_task.outputs['users_count'],
        ratings_count=data_task.outputs['ratings_count']
    )
    
    # Step 4: Evaluate models
    eval_task = evaluate_models(
        cf_model_path=cf_task.outputs['model_path'],
        cb_tfidf_path=cb_task.outputs['tfidf_path'],
        cb_similarity_path=cb_task.outputs['similarity_path']
    )
    
    # Step 5: Deploy models
    deploy_task = deploy_model(
        cf_model_path=cf_task.outputs['model_path'],
        cb_tfidf_path=cb_task.outputs['tfidf_path'],
        cb_similarity_path=cb_task.outputs['similarity_path'],
        metrics=eval_task.outputs
    )

if __name__ == "__main__":
    # Compile the pipeline
    logger.info("Compiling Kubeflow pipeline...")
    kfp.compiler.Compiler().compile(
        recommender_pipeline,
        "pipeline.yaml"
    )
    logger.info("Pipeline compiled successfully to pipeline.yaml")
