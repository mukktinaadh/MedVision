"""Configuration management for MedVision."""
import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings."""

    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    MODELS_DIR: Path = DATA_DIR / "models"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"

    # Model settings
    VISION_MODEL_NAME: str = "google/vit-base-patch16-224"
    TEXT_MODEL_NAME: str = "emilyalsentzer/Bio_ClinicalBERT"
    NUM_CLASSES: int = 5
    IMAGE_SIZE: int = 224
    MAX_TEXT_LENGTH: int = 512

    # Training settings
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 2e-5
    NUM_EPOCHS: int = 10
    WARMUP_STEPS: int = 500
    WEIGHT_DECAY: float = 0.01

    # API settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    CORS_ORIGINS: list = ["http://localhost:8501"]

    # Security
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # MLflow
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "medvision"

    # Device
    DEVICE: str = "cpu"  # Will auto-detect MPS for Apple Silicon

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

# Create directories
settings.DATA_DIR.mkdir(exist_ok=True)
settings.MODELS_DIR.mkdir(exist_ok=True)
settings.LOGS_DIR.mkdir(exist_ok=True)
