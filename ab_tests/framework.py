"""
A/B Testing Framework for Course Recommender System.
Provides comprehensive A/B testing capabilities for recommendation algorithms.
"""

import random
import hashlib
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from collections import defaultdict, Counter
import pandas as pd
import numpy as np
from config import config

logger = logging.getLogger(__name__)

class ABTestFramework:
    """Comprehensive A/B testing framework for recommendation systems."""
    
    def __init__(self, traffic_split: float = 0.5, salt: str = None):
        self.traffic_split = traffic_split
        self.salt = salt or config.s3_bucket or "default_salt"
        self.experiments = {}
        self.metrics = defaultdict(list)
        self.user_assignments = {}
        
    def get_variant(self, user_id: int, experiment_name: str = "default") -> str:
        """Get A/B test variant for a user using consistent hashing."""
        # Create consistent hash for user
        user_hash = self._create_user_hash(user_id)
        
        # Use hash to determine variant (ensures consistent assignment)
        hash_value = int(user_hash, 16)
        if hash_value % 100 < self.traffic_split * 100:
            variant = "A"
        else:
            variant = "B"
        
        # Store assignment
        self.user_assignments[(user_id, experiment_name)] = variant
        
        logger.debug(f"User {user_id} assigned to variant {variant} for experiment {experiment_name}")
        return variant
    
    def _create_user_hash(self, user_id: int) -> str:
        """Create consistent hash for user ID."""
        user_string = f"{user_id}_{self.salt}"
        return hashlib.md5(user_string.encode()).hexdigest()
    
    def log_experiment(self, user_id: int, variant: str, outcome: str, 
                      experiment_name: str = "default", metadata: Dict = None):
        """Log experiment results."""
        timestamp = datetime.now()
        
        experiment_data = {
            'user_id': user_id,
            'variant': variant,
            'outcome': outcome,
            'experiment_name': experiment_name,
            'timestamp': timestamp.isoformat(),
            'metadata': metadata or {}
        }
        
        # Store in memory (in production, this would go to a database)
        self.metrics[experiment_name].append(experiment_data)
        
        logger.info(f"Experiment logged: {experiment_name} - User {user_id}, Variant {variant}, Outcome {outcome}")
    
    def log_recommendation_metrics(self, user_id: int, variant: str, 
                                 recommendations: List[Dict], 
                                 user_actions: Dict[str, Any] = None,
                                 experiment_name: str = "recommendation_quality"):
        """Log recommendation-specific metrics."""
        metadata = {
            'recommendation_count': len(recommendations),
            'recommendation_ids': [r.get('course_id') for r in recommendations],
            'user_actions': user_actions or {}
        }
        
        # Calculate engagement metrics
        if user_actions:
            engagement_score = self._calculate_engagement_score(user_actions)
            metadata['engagement_score'] = engagement_score
            outcome = f"engagement_{engagement_score}"
        else:
            outcome = "recommendations_generated"
        
        self.log_experiment(user_id, variant, outcome, experiment_name, metadata)
    
    def _calculate_engagement_score(self, user_actions: Dict[str, Any]) -> float:
        """Calculate engagement score based on user actions."""
        score = 0.0
        
        # Weight different actions
        action_weights = {
            'click': 1.0,
            'view': 0.5,
            'enroll': 5.0,
            'complete': 10.0,
            'rate': 2.0,
            'share': 3.0
        }
        
        for action, count in user_actions.items():
            if action in action_weights:
                score += action_weights[action] * count
        
        return score
    
    def get_experiment_results(self, experiment_name: str = "default", 
                             time_window: Optional[timedelta] = None) -> Dict[str, Any]:
        """Get A/B test results for an experiment."""
        if experiment_name not in self.metrics:
            return {}
        
        experiment_data = self.metrics[experiment_name]
        
        # Filter by time window if specified
        if time_window:
            cutoff_time = datetime.now() - time_window
            experiment_data = [
                data for data in experiment_data 
                if datetime.fromisoformat(data['timestamp']) > cutoff_time
            ]
        
        if not experiment_data:
            return {}
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(experiment_data)
        
        # Group by variant
        variant_stats = {}
        for variant in df['variant'].unique():
            variant_data = df[df['variant'] == variant]
            
            # Calculate basic statistics
            variant_stats[variant] = {
                'count': len(variant_data),
                'unique_users': variant_data['user_id'].nunique(),
                'outcomes': variant_data['outcome'].value_counts().to_dict()
            }
        
        # Calculate statistical significance
        significance_results = self._calculate_statistical_significance(df)
        
        return {
            'experiment_name': experiment_name,
            'total_participants': len(df),
            'unique_users': df['user_id'].nunique(),
            'time_window': time_window.total_seconds() if time_window else None,
            'variant_stats': variant_stats,
            'statistical_significance': significance_results,
            'recommendations': self._generate_recommendations(variant_stats, significance_results)
        }
    
    def _calculate_statistical_significance(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate statistical significance between variants."""
        try:
            from scipy import stats
            
            # Focus on engagement outcomes
            engagement_outcomes = df[df['outcome'].str.startswith('engagement_')]
            
            if len(engagement_outcomes) == 0:
                return {'significant': False, 'p_value': 1.0, 'method': 'no_engagement_data'}
            
            # Extract engagement scores
            variant_a_scores = []
            variant_b_scores = []
            
            for _, row in engagement_outcomes.iterrows():
                score = row.get('metadata', {}).get('engagement_score', 0)
                if row['variant'] == 'A':
                    variant_a_scores.append(score)
                else:
                    variant_b_scores.append(score)
            
            if len(variant_a_scores) < 10 or len(variant_b_scores) < 10:
                return {'significant': False, 'p_value': 1.0, 'method': 'insufficient_sample_size'}
            
            # Perform t-test
            t_stat, p_value = stats.ttest_ind(variant_a_scores, variant_b_scores)
            
            return {
                'significant': p_value < 0.05,
                'p_value': p_value,
                't_statistic': t_stat,
                'method': 't_test',
                'variant_a_mean': np.mean(variant_a_scores),
                'variant_b_mean': np.mean(variant_b_scores),
                'variant_a_std': np.std(variant_a_scores),
                'variant_b_std': np.std(variant_b_scores)
            }
            
        except ImportError:
            logger.warning("scipy not available, cannot calculate statistical significance")
            return {'significant': False, 'p_value': 1.0, 'method': 'scipy_not_available'}
        except Exception as e:
            logger.error(f"Error calculating statistical significance: {e}")
            return {'significant': False, 'p_value': 1.0, 'method': 'error'}
    
    def _generate_recommendations(self, variant_stats: Dict, significance_results: Dict) -> List[str]:
        """Generate recommendations based on A/B test results."""
        recommendations = []
        
        if not significance_results.get('significant', False):
            recommendations.append("Continue running the experiment - no significant difference detected yet")
            return recommendations
        
        # Compare variant performance
        variant_a_mean = significance_results.get('variant_a_mean', 0)
        variant_b_mean = significance_results.get('variant_b_mean', 0)
        
        if variant_a_mean > variant_b_mean:
            recommendations.append("Variant A shows better performance - consider deploying to all users")
        else:
            recommendations.append("Variant B shows better performance - consider deploying to all users")
        
        # Sample size recommendations
        total_participants = sum(stats['count'] for stats in variant_stats.values())
        if total_participants < 1000:
            recommendations.append("Consider increasing sample size for more reliable results")
        
        return recommendations
    
    def create_experiment(self, experiment_name: str, variants: List[str], 
                         traffic_splits: List[float] = None) -> bool:
        """Create a new A/B test experiment."""
        if experiment_name in self.experiments:
            logger.warning(f"Experiment {experiment_name} already exists")
            return False
        
        if traffic_splits is None:
            # Equal split
            traffic_splits = [1.0 / len(variants)] * len(variants)
        
        if abs(sum(traffic_splits) - 1.0) > 0.01:
            logger.error("Traffic splits must sum to 1.0")
            return False
        
        self.experiments[experiment_name] = {
            'variants': variants,
            'traffic_splits': traffic_splits,
            'created_at': datetime.now().isoformat(),
            'status': 'active'
        }
        
        logger.info(f"Created experiment {experiment_name} with variants {variants}")
        return True
    
    def stop_experiment(self, experiment_name: str) -> bool:
        """Stop an A/B test experiment."""
        if experiment_name not in self.experiments:
            logger.warning(f"Experiment {experiment_name} not found")
            return False
        
        self.experiments[experiment_name]['status'] = 'stopped'
        self.experiments[experiment_name]['stopped_at'] = datetime.now().isoformat()
        
        logger.info(f"Stopped experiment {experiment_name}")
        return True
    
    def get_experiment_summary(self) -> Dict[str, Any]:
        """Get summary of all experiments."""
        summary = {
            'total_experiments': len(self.experiments),
            'active_experiments': sum(1 for exp in self.experiments.values() if exp['status'] == 'active'),
            'experiments': {}
        }
        
        for exp_name, exp_data in self.experiments.items():
            summary['experiments'][exp_name] = {
                'status': exp_data['status'],
                'variants': exp_data['variants'],
                'traffic_splits': exp_data['traffic_splits'],
                'created_at': exp_data['created_at'],
                'total_events': len(self.metrics.get(exp_name, [])),
                'unique_users': len(set(event['user_id'] for event in self.metrics.get(exp_name, [])))
            }
        
        return summary
    
    def export_results(self, experiment_name: str = "default", 
                      format: str = "json") -> str:
        """Export experiment results to file."""
        results = self.get_experiment_results(experiment_name)
        
        if format == "json":
            filename = f"ab_test_results_{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, 'w') as f:
                json.dump(results, f, indent=2)
        elif format == "csv":
            if experiment_name in self.metrics:
                df = pd.DataFrame(self.metrics[experiment_name])
                filename = f"ab_test_results_{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                df.to_csv(filename, index=False)
            else:
                logger.warning(f"No data found for experiment {experiment_name}")
                return ""
        else:
            logger.error(f"Unsupported format: {format}")
            return ""
        
        logger.info(f"Exported results to {filename}")
        return filename

# Global instance
ab_test = ABTestFramework()
