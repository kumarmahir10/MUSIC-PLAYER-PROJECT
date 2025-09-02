from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, pipeline
import torch
import soundfile as sf
import uvicorn
from io import BytesIO
import cv2
import numpy as np
from PIL import Image
import logging
import os
from typing import Dict, List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load Hugging Face models
AUDIO_MODEL_NAME = "superb/hubert-base-superb-er"
FACE_MODEL_NAME = "HardlyHumans/Facial-expression-detection"

# Initialize models
try:
    # Audio emotion detection model
    audio_extractor = AutoFeatureExtractor.from_pretrained(AUDIO_MODEL_NAME)
    audio_model = AutoModelForAudioClassification.from_pretrained(AUDIO_MODEL_NAME)
    audio_pipe = pipeline("audio-classification", model=audio_model, feature_extractor=audio_extractor)
    
    # Face emotion detection model
    face_pipe = pipeline("image-classification", model=FACE_MODEL_NAME)
    
    logger.info("Models loaded successfully")
except Exception as e:
    logger.error(f"Error loading models: {e}")
    raise

# Create FastAPI app
app = FastAPI(
    title="Emotion Song Player API", 
    version="1.0.0",
    description="API for detecting emotions from audio and video, with song recommendations"
)

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import song service
try:
    from .services.song_service import song_service
except ImportError:
    # Fallback for direct execution
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from emotion_song_player.services.song_service import song_service

def get_song_recommendations(emotion: str, confidence: float) -> Dict:
    """Get song recommendations based on detected emotion"""
    return song_service.get_song_recommendations(emotion, confidence)

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Emotion Song Player API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "Audio emotion detection",
            "/predict_face": "Face emotion detection",
            "/emotions": "List supported emotions",
            "/health": "API health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "models_loaded": True}

@app.get("/emotions")
async def get_emotions():
    """Get list of supported emotions and their song mappings"""
    return {
        "supported_emotions": list(song_service.songs_database.keys()),
        "emotion_details": song_service.songs_database
    }

@app.get("/songs")
async def get_songs(emotion: str = None, limit: int = 10):
    """Get songs with optional emotion filtering"""
    if emotion:
        songs = song_service.songs_database.get(emotion.lower(), [])
        return {
            "emotion": emotion,
            "songs": songs[:limit],
            "total": len(songs)
        }
    else:
        # Return songs from all categories
        all_songs = []
        for category, songs in song_service.songs_database.items():
            for song in songs[:limit//len(song_service.songs_database)]:
                song_copy = song.copy()
                song_copy["emotion_category"] = category
                all_songs.append(song_copy)
        return {
            "songs": all_songs,
            "total": len(all_songs)
        }

@app.post("/songs")
async def add_song(emotion_category: str, song_data: Dict):
    """Add a new song to the database"""
    success = song_service.add_song(emotion_category, song_data)
    if success:
        return {"message": "Song added successfully", "song": song_data}
    else:
        raise HTTPException(status_code=400, detail="Failed to add song")

@app.delete("/songs/{emotion_category}/{song_title}")
async def remove_song(emotion_category: str, song_title: str):
    """Remove a song from the database"""
    success = song_service.remove_song(emotion_category, song_title)
    if success:
        return {"message": "Song removed successfully"}
    else:
        raise HTTPException(status_code=404, detail="Song not found")

@app.get("/songs/search")
async def search_songs(query: str, emotion_filter: str = None):
    """Search songs by title, artist, or genre"""
    results = song_service.search_songs(query, emotion_filter)
    return {
        "query": query,
        "emotion_filter": emotion_filter,
        "results": results,
        "total": len(results)
    }

@app.get("/songs/statistics")
async def get_song_statistics():
    """Get song database statistics"""
    return song_service.get_statistics()

@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    """Predict emotion from uploaded audio file"""
    try:
        # Validate file type
        if not file.content_type.startswith('audio/'):
            raise HTTPException(status_code=400, detail="File must be an audio file")
        
        # Check file size (limit to 10MB)
        if file.size and file.size > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File size must be less than 10MB")
        
        # Read uploaded audio into memory safely
        audio_bytes = await file.read()
        
        # Validate audio file
        try:
            audio_data, sr = sf.read(BytesIO(audio_bytes))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid audio file: {str(e)}")
        
        # Run prediction
        result = audio_pipe({"array": audio_data, "sampling_rate": sr})
        
        # Extract emotion and confidence
        emotion = result[0]["label"]
        confidence = float(result[0]["score"])
        
        # Get song recommendations
        recommendations = get_song_recommendations(emotion, confidence)
        
        logger.info(f"Audio emotion detected: {emotion} with confidence {confidence}")
        
        return JSONResponse(content=recommendations)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in audio prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/predict_face")
async def predict_face(file: UploadFile = File(...)):
    """Predict emotion from uploaded image file"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image file")
        
        # Check file size (limit to 5MB)
        if file.size and file.size > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File size must be less than 5MB")
        
        # Read uploaded image
        image_bytes = await file.read()
        
        # Convert to PIL Image
        try:
            image = Image.open(BytesIO(image_bytes))
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
        
        # Run face emotion detection
        results = face_pipe(image)
        
        # Get top emotion
        top_emotion = max(results, key=lambda x: x['score'])
        emotion = top_emotion['label']
        confidence = float(top_emotion['score'])
        
        # Get song recommendations
        recommendations = get_song_recommendations(emotion, confidence)
        
        logger.info(f"Face emotion detected: {emotion} with confidence {confidence}")
        
        return JSONResponse(content=recommendations)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in face prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/predict_batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """Predict emotions from multiple files (audio or images)"""
    try:
        if len(files) > 5:
            raise HTTPException(status_code=400, detail="Maximum 5 files allowed per batch")
        
        results = []
        
        for file in files:
            try:
                if file.content_type.startswith('audio/'):
                    # Process as audio
                    audio_bytes = await file.read()
                    audio_data, sr = sf.read(BytesIO(audio_bytes))
                    result = audio_pipe({"array": audio_data, "sampling_rate": sr})
                    emotion = result[0]["label"]
                    confidence = float(result[0]["score"])
                    file_type = "audio"
                elif file.content_type.startswith('image/'):
                    # Process as image
                    image_bytes = await file.read()
                    image = Image.open(BytesIO(image_bytes))
                    if image.mode != 'RGB':
                        image = image.convert('RGB')
                    result = face_pipe(image)
                    top_emotion = max(result, key=lambda x: x['score'])
                    emotion = top_emotion['label']
                    confidence = float(top_emotion['score'])
                    file_type = "image"
                else:
                    results.append({
                        "filename": file.filename,
                        "error": "Unsupported file type"
                    })
                    continue
                
                recommendations = get_song_recommendations(emotion, confidence)
                results.append({
                    "filename": file.filename,
                    "file_type": file_type,
                    "emotion": emotion,
                    "confidence": confidence,
                    "recommendations": recommendations
                })
                
            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "error": str(e)
                })
        
        return {"batch_results": results}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in batch prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# Run the app if executed directly
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

