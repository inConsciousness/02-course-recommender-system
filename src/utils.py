"""
Utility functions for the course recommender system.
"""

import logging
import json
import os
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import hashlib
import pickle
from config import config

logger = logging.getLogger(__name__)

def setup_logging(log_level: str = None, log_file: str = None):
    """Set up logging configuration."""
    if log_level is None:
        log_level = config.log_level
    
    # Create logs directory if it doesn't exist
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )

def load_config_file(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        import yaml
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config_data
    except Exception as e:
        logger.error(f"Error loading configuration from {config_path}: {e}")
        return {}

def save_model(model: Any, filepath: str, metadata: Dict[str, Any] = None):
    """Save a model with metadata."""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        
        # Save metadata if provided
        if metadata:
            metadata_path = filepath.replace('.pkl', '_metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {filepath}")
        
    except Exception as e:
        logger.error(f"Error saving model to {filepath}: {e}")
        raise

def load_model(filepath: str) -> Any:
    """Load a model from file."""
    try:
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {filepath}")
        return model
    except Exception as e:
        logger.error(f"Error loading model from {filepath}: {e}")
        raise

def calculate_similarity(vector1: List[float], vector2: List[float], method: str = 'cosine') -> float:
    """Calculate similarity between two vectors."""
    import numpy as np
    
    if method == 'cosine':
        # Cosine similarity
        dot_product = np.dot(vector1, vector2)
        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    elif method == 'euclidean':
        # Euclidean distance (converted to similarity)
        distance = np.linalg.norm(np.array(vector1) - np.array(vector2))
        return 1 / (1 + distance)
    
    elif method == 'pearson':
        # Pearson correlation
        return np.corrcoef(vector1, vector2)[0, 1]
    
    else:
        raise ValueError(f"Unknown similarity method: {method}")

def normalize_ratings(ratings: List[float], method: str = 'minmax') -> List[float]:
    """Normalize ratings to a specific range."""
    import numpy as np
    
    if method == 'minmax':
        # Min-max normalization to [0, 1]
        min_rating = min(ratings)
        max_rating = max(ratings)
        
        if max_rating == min_rating:
            return [0.5] * len(ratings)
        
        return [(r - min_rating) / (max_rating - min_rating) for r in ratings]
    
    elif method == 'zscore':
        # Z-score normalization
        mean_rating = np.mean(ratings)
        std_rating = np.std(ratings)
        
        if std_rating == 0:
            return [0.0] * len(ratings)
        
        return [(r - mean_rating) / std_rating for r in ratings]
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")

def create_user_hash(user_id: int, salt: str = None) -> str:
    """Create a hash for user ID for consistent A/B testing."""
    if salt is None:
        salt = config.s3_bucket or "default_salt"
    
    user_string = f"{user_id}_{salt}"
    return hashlib.md5(user_string.encode()).hexdigest()

def get_cache_key(prefix: str, **kwargs) -> str:
    """Generate a cache key from parameters."""
    # Sort kwargs for consistent key generation
    sorted_items = sorted(kwargs.items())
    key_parts = [prefix] + [f"{k}_{v}" for k, v in sorted_items]
    return "_".join(key_parts)

def validate_rating(rating: float, min_rating: float = 1.0, max_rating: float = 5.0) -> bool:
    """Validate that a rating is within acceptable range."""
    return min_rating <= rating <= max_rating

def validate_user_id(user_id: int) -> bool:
    """Validate user ID format."""
    return isinstance(user_id, int) and user_id > 0

def validate_course_id(course_id: int) -> bool:
    """Validate course ID format."""
    return isinstance(course_id, int) and course_id > 0

def format_recommendation_response(recommendations: List[Dict], 
                                 user_id: int, 
                                 method: str,
                                 include_metadata: bool = True) -> Dict:
    """Format recommendation response."""
    response = {
        'user_id': user_id,
        'recommendations': recommendations,
        'method': method,
        'timestamp': datetime.now().isoformat(),
        'count': len(recommendations)
    }
    
    if include_metadata:
        response['metadata'] = {
            'version': '1.0.0',
            'model_path': config.model_path,
            'log_level': config.log_level
        }
    
    return response

def calculate_recommendation_metrics(predictions: List[float], 
                                   actuals: List[float]) -> Dict[str, float]:
    """Calculate recommendation quality metrics."""
    import numpy as np
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    
    if len(predictions) != len(actuals):
        raise ValueError("Predictions and actuals must have the same length")
    
    if len(predictions) == 0:
        return {}
    
    metrics = {
        'mse': mean_squared_error(actuals, predictions),
        'rmse': np.sqrt(mean_squared_error(actuals, predictions)),
        'mae': mean_absolute_error(actuals, predictions),
        'mean_prediction': np.mean(predictions),
        'mean_actual': np.mean(actuals),
        'correlation': np.corrcoef(predictions, actuals)[0, 1] if len(predictions) > 1 else 0.0
    }
    
    return metrics

def create_backup_filename(original_path: str) -> str:
    """Create a backup filename with timestamp."""
    directory = os.path.dirname(original_path)
    filename = os.path.basename(original_path)
    name, ext = os.path.splitext(filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_filename = f"{name}_backup_{timestamp}{ext}"
    return os.path.join(directory, backup_filename)

def cleanup_old_backups(directory: str, max_backups: int = 5):
    """Clean up old backup files, keeping only the most recent ones."""
    try:
        backup_files = []
        for filename in os.listdir(directory):
            if filename.endswith('_backup_') and os.path.isfile(os.path.join(directory, filename)):
                backup_files.append(filename)
        
        # Sort by modification time (newest first)
        backup_files.sort(key=lambda x: os.path.getmtime(os.path.join(directory, x)), reverse=True)
        
        # Remove old backups
        for old_backup in backup_files[max_backups:]:
            old_path = os.path.join(directory, old_backup)
            os.remove(old_path)
            logger.info(f"Removed old backup: {old_path}")
            
    except Exception as e:
        logger.error(f"Error cleaning up old backups: {e}")

def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage information."""
    try:
        import psutil
        process = psutil.Process()
        memory_info = process.memory_info()
        
        return {
            'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size in MB
            'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size in MB
            'percent': process.memory_percent()
        }
    except ImportError:
        logger.warning("psutil not available, cannot get memory usage")
        return {}

def log_performance_metrics(operation: str, duration: float, **kwargs):
    """Log performance metrics for monitoring."""
    metrics = {
        'operation': operation,
        'duration_seconds': duration,
        'timestamp': datetime.now().isoformat(),
        **kwargs
    }
    
    logger.info(f"Performance metrics: {json.dumps(metrics)}")

def retry_on_failure(func, max_retries: int = 3, delay: float = 1.0):
    """Decorator to retry function on failure."""
    import time
    
    def wrapper(*args, **kwargs):
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error(f"Function {func.__name__} failed after {max_retries} attempts: {e}")
                    raise
                else:
                    logger.warning(f"Function {func.__name__} failed (attempt {attempt + 1}/{max_retries}): {e}")
                    time.sleep(delay * (2 ** attempt))  # Exponential backoff
    
    return wrapper
