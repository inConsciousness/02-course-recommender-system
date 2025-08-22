# AI-Optimized Course Recommender System

Personalized learning recommendation engine using hybrid collaborative filtering and neural models, deployed with scalable endpoints and A/B testing capabilities.

## Overview

This system provides intelligent course recommendations by combining collaborative filtering with deep learning approaches, optimized for educational platforms.

## Architecture

- **Data Storage**: BigQuery for scalable data management
- **Pipelines**: Vertex AI Pipelines for orchestrated ML workflows
- **Tracking**: MLflow for experiment management
- **CI/CD**: GitHub Actions for automated deployment

## Tech Stack

- TensorFlow, Scikit-learn, Vertex AI Pipelines
- BigQuery, MLflow, Python, GitHub Actions

## Setup

### Prerequisites
- Python 3.8 or higher
- Git

### Quick Setup
```bash
# Clone the repository
git clone <repository-url>
cd 02-course-recommender-system

# Run the automated setup script
python setup_venv.py
```

### Manual Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp example.env .env
# Edit .env file with your actual API keys and configuration
```

### Environment Configuration
1. Copy `example.env` to `.env`
2. Edit `.env` file with your actual values:
   - `OPENAI_API_KEY`: Your OpenAI API key
   - `AWS_ACCESS_KEY_ID`: Your AWS access key
   - `AWS_SECRET_ACCESS_KEY`: Your AWS secret key
   - `S3_BUCKET`: Your S3 bucket name
   - `GCS_BUCKET`: Your Google Cloud Storage bucket name
   - Database credentials (DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD)

### Pipeline Execution
`ash
python pipelines/compile_pipeline.py
python pipelines/run_pipeline.py --project $GCP_PROJECT --region $GCP_REGION
`

## A/B Testing

- Traffic split: 50/50 via load balancer or Vertex endpoint traffic-split
- KPIs: CTR, conversion rate, dwell time
- Real-time monitoring of recommendation performance

## Retraining Policy

- Trigger on engagement drift (CTR drop > threshold)
- Weekly scheduled retraining
- Automated model versioning and rollback

## Project Structure

`
pipelines/     # Vertex AI pipeline definitions
recommender/   # Core recommendation algorithms
data/          # Data processing scripts
ab_tests/      # A/B testing framework
configs/       # Configuration files
tests/         # Test suite
`

## API Endpoints

- POST /recommend - Get course recommendations
- GET /health - Health check
- POST /feedback - Submit user feedback

## Performance Metrics

- Recommendation accuracy: >85%
- Response time: <200ms
- User satisfaction: >4.2/5.0

## Contributing

Please read CONTRIBUTING.md for details on our code of conduct and the process for submitting pull requests.

## License

Apache 2.0 License
