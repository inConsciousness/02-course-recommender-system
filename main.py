#!/usr/bin/env python3
"""
Main entry point for the Course Recommender System.
Runs the FastAPI server with proper configuration.
"""

import uvicorn
from recommender.api import app
from config import config
import logging

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def main():
    """Main function to run the application."""
    logger.info("Starting Course Recommender System...")
    logger.info(f"Log level: {config.log_level}")
    logger.info(f"Model path: {config.model_path}")
    
    # Run the FastAPI server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level=config.log_level.lower(),
        reload=True  # Enable auto-reload for development
    )

if __name__ == "__main__":
    main()
