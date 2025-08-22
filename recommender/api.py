from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import logging
from config import config
from .engine import recommender_engine
from ab_tests.framework import ab_test

# Configure logging
logging.basicConfig(level=getattr(logging, config.log_level))
logger = logging.getLogger(__name__)

# Pydantic models
class RecommendationRequest(BaseModel):
    user_id: int = Field(..., description="User ID for recommendations")
    course_count: int = Field(default=5, ge=1, le=20, description="Number of recommendations")
    method: str = Field(default="hybrid", description="Recommendation method: hybrid, collaborative, content")

class RatingRequest(BaseModel):
    user_id: int = Field(..., description="User ID")
    course_id: int = Field(..., description="Course ID")
    rating: int = Field(..., ge=1, le=5, description="Rating (1-5)")

class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: List[dict]
    method: str
    variant: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    db_host: str
    model_loaded: bool
    total_users: int
    total_courses: int

# Create FastAPI app
app = FastAPI(
    title="Course Recommender API",
    description="AI-powered course recommendation system with hybrid filtering",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Course Recommender API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        total_users = len(recommender_engine.user_item_matrix['user_id'].unique())
        total_courses = len(recommender_engine.course_features)
        return HealthResponse(
            status="healthy",
            db_host=config.db_host,
            model_loaded=True,
            total_users=total_users,
            total_courses=total_courses
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")

@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """Get course recommendations for a user."""
    try:
        logger.info(f"Getting recommendations for user {request.user_id}")
        
        # A/B testing
        variant = ab_test.get_variant(request.user_id)
        
        # Get recommendations based on method
        recommendations = recommender_engine.get_recommendations(
            user_id=request.user_id,
            n_recommendations=request.course_count,
            method=request.method
        )
        
        # Log experiment
        ab_test.log_experiment(
            user_id=request.user_id,
            variant=variant,
            outcome=f"recommendations_generated_{len(recommendations)}"
        )
        
        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations,
            method=request.method,
            variant=variant
        )
        
    except Exception as e:
        logger.error(f"Error getting recommendations: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/rate")
async def add_rating(request: RatingRequest):
    """Add a user rating for a course."""
    try:
        logger.info(f"Adding rating: User {request.user_id}, Course {request.course_id}, Rating {request.rating}")
        
        recommender_engine.add_rating(
            user_id=request.user_id,
            course_id=request.course_id,
            rating=request.rating
        )
        
        return {"message": "Rating added successfully"}
        
    except Exception as e:
        logger.error(f"Error adding rating: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/courses")
async def get_courses(
    category: Optional[str] = Query(None, description="Filter by category"),
    difficulty: Optional[str] = Query(None, description="Filter by difficulty"),
    limit: int = Query(50, ge=1, le=100, description="Number of courses to return")
):
    """Get available courses with optional filtering."""
    try:
        courses = recommender_engine.course_features.copy()
        
        # Apply filters
        if category:
            courses = courses[courses['category'] == category]
        if difficulty:
            courses = courses[courses['difficulty'] == difficulty]
        
        # Limit results
        courses = courses.head(limit)
        
        return {
            "courses": courses.to_dict('records'),
            "total": len(courses),
            "filters": {
                "category": category,
                "difficulty": difficulty
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting courses: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/stats")
async def get_statistics():
    """Get system statistics."""
    try:
        total_users = len(recommender_engine.user_item_matrix['user_id'].unique())
        total_courses = len(recommender_engine.course_features)
        total_ratings = len(recommender_engine.user_item_matrix)
        avg_rating = recommender_engine.user_item_matrix['rating'].mean()
        
        return {
            "total_users": total_users,
            "total_courses": total_courses,
            "total_ratings": total_ratings,
            "average_rating": round(avg_rating, 2),
            "rating_distribution": recommender_engine.user_item_matrix['rating'].value_counts().to_dict()
        }
        
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/retrain")
async def retrain_model():
    """Trigger model retraining."""
    try:
        logger.info("Starting model retraining...")
        
        # Recompute similarity matrices
        recommender_engine._compute_similarity_matrices()
        
        # Save updated models
        recommender_engine._save_models()
        
        return {"message": "Model retraining completed successfully"}
        
    except Exception as e:
        logger.error(f"Error retraining model: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
