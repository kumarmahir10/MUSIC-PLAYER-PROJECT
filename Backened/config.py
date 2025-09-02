import os
from typing import Optional
from pydantic import BaseSettings

class Settings(BaseSettings):
    """Application settings and configuration"""
    
    # API Configuration
    API_TITLE: str = "Emotion Song Player API"
    API_VERSION: str = "1.0.0"
    API_DESCRIPTION: str = "API for detecting emotions from audio and video, with song recommendations"
    
    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    RELOAD: bool = True
    
    # Model Configuration
    AUDIO_MODEL_NAME: str = "superb/hubert-base-superb-er"
    FACE_MODEL_NAME: str = "HardlyHumans/Facial-expression-detection"
    
    # File Upload Limits
    MAX_AUDIO_SIZE: int = 10 * 1024 * 1024  # 10MB
    MAX_IMAGE_SIZE: int = 5 * 1024 * 1024   # 5MB
    MAX_BATCH_FILES: int = 5
    
    # CORS Configuration
    CORS_ORIGINS: list = ["*"]
    CORS_CREDENTIALS: bool = True
    CORS_METHODS: list = ["*"]
    CORS_HEADERS: list = ["*"]
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Song Database Configuration
    SONG_DATABASE_URL: Optional[str] = None
    ENABLE_SPOTIFY_INTEGRATION: bool = False
    SPOTIFY_CLIENT_ID: Optional[str] = None
    SPOTIFY_CLIENT_SECRET: Optional[str] = None
    
    # Security Configuration
    API_KEY_HEADER: str = "X-API-Key"
    API_KEY: Optional[str] = None
    ENABLE_RATE_LIMITING: bool = False
    RATE_LIMIT_PER_MINUTE: int = 60
    
    # Cache Configuration
    ENABLE_CACHING: bool = True
    CACHE_TTL: int = 3600  # 1 hour
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Global settings instance
settings = Settings()

# Environment-specific overrides
if os.getenv("ENVIRONMENT") == "production":
    settings.RELOAD = False
    settings.LOG_LEVEL = "WARNING"
    settings.CORS_ORIGINS = ["https://yourdomain.com"]
    settings.ENABLE_RATE_LIMITING = True

if os.getenv("ENVIRONMENT") == "development":
    settings.LOG_LEVEL = "DEBUG"
    settings.CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
