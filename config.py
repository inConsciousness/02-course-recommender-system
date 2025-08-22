import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    def __init__(self):
        self.db_host = os.getenv("DB_HOST", "localhost")
        self.db_port = int(os.getenv("DB_PORT", "5432"))
        self.db_name = os.getenv("DB_NAME", "project_db")
        self.db_user = os.getenv("DB_USER", "username")
        self.db_password = os.getenv("DB_PASSWORD", "password")
        
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
        self.aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        
        self.s3_bucket = os.getenv("S3_BUCKET", "default-bucket")
        self.gcs_bucket = os.getenv("GCS_BUCKET", "default-gcs-bucket")
        
        self.model_path = os.getenv("MODEL_PATH", "models/")
        self.log_level = os.getenv("LOG_LEVEL", "INFO")

config = Config()
