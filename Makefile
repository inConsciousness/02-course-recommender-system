# Makefile for Course Recommender System

.PHONY: help setup install test run clean docker-build docker-run lint format

# Default target
help:
	@echo "Course Recommender System - Available Commands:"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  setup          - Set up virtual environment and install dependencies"
	@echo "  install        - Install dependencies"
	@echo ""
	@echo "Development:"
	@echo "  run            - Run the application"
	@echo "  test           - Run tests"
	@echo "  lint           - Run linting"
	@echo "  format         - Format code"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build   - Build Docker image"
	@echo "  docker-run     - Run Docker container"
	@echo ""
	@echo "Pipeline:"
	@echo "  compile-pipeline - Compile Kubeflow pipeline"
	@echo "  run-pipeline   - Run ML pipeline"
	@echo ""
	@echo "Utilities:"
	@echo "  clean          - Clean up generated files"
	@echo "  generate-data  - Generate sample data"

# Setup virtual environment and install dependencies
setup:
	@echo "Setting up Course Recommender System..."
	python setup_venv.py

# Install dependencies
install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt

# Run the application
run:
	@echo "Starting Course Recommender System..."
	python main.py

# Run tests
test:
	@echo "Running tests..."
	python -m pytest tests/ -v --cov=recommender --cov=data --cov=ab_tests

# Run linting
lint:
	@echo "Running linting..."
	flake8 recommender/ data/ ab_tests/ tests/ --max-line-length=100 --ignore=E501,W503
	mypy recommender/ data/ ab_tests/ --ignore-missing-imports

# Format code
format:
	@echo "Formatting code..."
	black recommender/ data/ ab_tests/ tests/ --line-length=100
	isort recommender/ data/ ab_tests/ tests/

# Build Docker image
docker-build:
	@echo "Building Docker image..."
	docker build -t course-recommender .

# Run Docker container
docker-run:
	@echo "Running Docker container..."
	docker run -p 8000:8000 --env-file .env course-recommender

# Compile Kubeflow pipeline
compile-pipeline:
	@echo "Compiling Kubeflow pipeline..."
	python pipelines/compile_pipeline.py

# Run ML pipeline
run-pipeline:
	@echo "Running ML pipeline..."
	python pipelines/run_pipeline.py --project $(GCP_PROJECT) --region $(GCP_REGION)

# Generate sample data
generate-data:
	@echo "Generating sample data..."
	python -c "from data.processor import data_processor; data_processor.load_sample_data(); data_processor.save_data_to_files()"

# Clean up generated files
clean:
	@echo "Cleaning up..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/
	rm -rf dist/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf models/
	rm -rf logs/
	rm -f pipeline.yaml

# Development setup
dev-setup: setup install generate-data
	@echo "Development environment ready!"

# Production setup
prod-setup: install
	@echo "Production environment ready!"

# Quick start
quick-start: dev-setup run
