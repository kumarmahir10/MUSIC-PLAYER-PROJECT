# Emotion Song Player Package
# A comprehensive system for detecting emotions from audio and video inputs
# and providing personalized song recommendations

__version__ = "1.0.0"
__author__ = "Emotion Song Player Team"
__description__ = "AI-powered emotion detection and music recommendation system"

from .main import app
from .services.song_service import song_service

__all__ = ['app', 'song_service']
