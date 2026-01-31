"""
Sentry - Road Damage Detection API

A professional REST API for detecting road damage using YOLO and CNN models.
This API provides endpoints for image analysis via URL or file upload.

Author: Final Year Project
Version: 1.0.0
"""

import os
import sys
import io
import time
import uuid
import base64
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum

import requests
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException, UploadFile, File, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, HttpUrl

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

# Get the base directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model paths - Try new clean structure first, then fallback to old paths
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolo", "best.pt")
CNN_MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn", "best_model.pth")

# Fallback to old paths if new ones don't exist
if not os.path.exists(YOLO_MODEL_PATH):
    YOLO_MODEL_PATH = os.path.join(BASE_DIR, "runs", "road_damage_detection", "weights", "best.pt")
if not os.path.exists(CNN_MODEL_PATH):
    CNN_MODEL_PATH = os.path.join(BASE_DIR, "runs", "cnn_classification", "best_model.pth")

# Class names for road damage
CLASS_NAMES = ['pothole', 'crack', 'road_damage']
CLASS_DESCRIPTIONS = {
    'pothole': 'A hole or depression in the road surface',
    'crack': 'Linear fractures or breaks in the pavement',
    'road_damage': 'General deterioration or damage to the road surface'
}

# API Metadata
API_TITLE = "Sentry - Road Damage Detection API"
API_DESCRIPTION = """
🛡️ **Sentry** - Automated road damage detection and classification using YOLOv8 and ResNet18 CNN models.

## Models

- **YOLOv8**: Object detection with bounding boxes (81.19% accuracy)
- **ResNet18 CNN**: Image classification (72.28% accuracy)

## Damage Classes

| ID | Class | Description |
|----|-------|-------------|
| 0 | Pothole | Holes in road surface |
| 1 | Crack | Linear fractures |
| 2 | Road Damage | General deterioration |
"""

API_VERSION = "1.0.0"
API_CONTACT = {
    "name": "Sentry Team",
    "email": "support@sentry-roads.com",
}

# ============================================================================
# Initialize FastAPI App
# ============================================================================

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    contact=API_CONTACT,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=[
        {"name": "Health", "description": "Health check endpoints"},
        {"name": "Detection", "description": "Road damage detection endpoints"},
        {"name": "Classification", "description": "Road damage classification endpoints"},
        {"name": "Analysis", "description": "Comprehensive analysis endpoints"},
        {"name": "Models", "description": "Model information and comparison"},
    ]
)

# Add CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Global Variables for Models
# ============================================================================

yolo_model = None
cnn_model = None
device = None

# ============================================================================
# Pydantic Models (Request/Response Schemas)
# ============================================================================

class ModelType(str, Enum):
    """Available model types for detection"""
    YOLO = "yolo"
    CNN = "cnn"
    BOTH = "both"


class BoundingBox(BaseModel):
    """Bounding box coordinates"""
    x1: float = Field(..., description="Top-left X coordinate")
    y1: float = Field(..., description="Top-left Y coordinate")
    x2: float = Field(..., description="Bottom-right X coordinate")
    y2: float = Field(..., description="Bottom-right Y coordinate")
    width: float = Field(..., description="Width of bounding box")
    height: float = Field(..., description="Height of bounding box")


class Detection(BaseModel):
    """Single detection result"""
    class_id: int = Field(..., description="Class ID (0=pothole, 1=crack, 2=road_damage)")
    class_name: str = Field(..., description="Human-readable class name")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence score")
    bounding_box: Optional[BoundingBox] = Field(None, description="Bounding box (YOLO only)")


class ImageAnalysisResult(BaseModel):
    """Result of analyzing a single image"""
    success: bool = Field(..., description="Whether analysis was successful")
    model_used: str = Field(..., description="Model used for analysis")
    image_url: Optional[str] = Field(None, description="Source image URL if provided")
    filename: Optional[str] = Field(None, description="Filename if uploaded")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    image_size: Dict[str, int] = Field(..., description="Image dimensions")
    detections: List[Detection] = Field(default=[], description="List of detections")
    primary_class: Optional[str] = Field(None, description="Primary detected class")
    total_detections: int = Field(..., description="Total number of detections")
    timestamp: str = Field(..., description="Analysis timestamp")


class URLRequest(BaseModel):
    """Request body for URL-based analysis"""
    url: HttpUrl = Field(..., description="URL of the image to analyze")
    model: ModelType = Field(default=ModelType.YOLO, description="Model to use for detection")
    confidence_threshold: float = Field(default=0.25, ge=0.1, le=1.0, description="Minimum confidence threshold")


class BatchURLRequest(BaseModel):
    """Request body for batch URL analysis"""
    urls: List[HttpUrl] = Field(..., description="List of image URLs to analyze", max_items=10)
    model: ModelType = Field(default=ModelType.YOLO, description="Model to use for detection")
    confidence_threshold: float = Field(default=0.25, ge=0.1, le=1.0, description="Minimum confidence threshold")


class ComparisonResult(BaseModel):
    """Comparison result between YOLO and CNN"""
    yolo_result: ImageAnalysisResult
    cnn_result: ImageAnalysisResult
    agreement: bool = Field(..., description="Whether both models agree on primary class")
    recommended_model: str = Field(..., description="Recommended model based on confidence")


class ModelInfo(BaseModel):
    """Information about a model"""
    name: str
    type: str
    accuracy: float
    description: str
    classes: List[str]
    input_size: str
    inference_time_avg_ms: float


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    timestamp: str
    models_loaded: Dict[str, bool]
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Error response model"""
    success: bool = False
    error: str
    detail: Optional[str] = None
    timestamp: str


# ============================================================================
# Startup Event - Load Models
# ============================================================================

startup_time = None

@app.on_event("startup")
async def load_models():
    """Load ML models on startup"""
    global yolo_model, cnn_model, device, startup_time
    
    startup_time = time.time()
    logger.info("=" * 60)
    logger.info("🛡️ Starting Sentry - Road Damage Detection...")
    logger.info("=" * 60)
    
    # Import ML libraries
    try:
        import torch
        from ultralytics import YOLO
        from torchvision import models
        import torch.nn as nn
        
        # Set device
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        
        logger.info(f"Using device: {device}")
        
        # Load YOLO model
        if os.path.exists(YOLO_MODEL_PATH):
            logger.info(f"Loading YOLO model from: {YOLO_MODEL_PATH}")
            yolo_model = YOLO(YOLO_MODEL_PATH)
            logger.info("✅ YOLO model loaded successfully")
        else:
            logger.warning(f"⚠️ YOLO model not found at: {YOLO_MODEL_PATH}")
        
        # Load CNN model
        if os.path.exists(CNN_MODEL_PATH):
            logger.info(f"Loading CNN model from: {CNN_MODEL_PATH}")
            
            # Create model architecture
            cnn_model = models.resnet18(weights=None)
            num_features = cnn_model.fc.in_features
            cnn_model.fc = nn.Sequential(
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, 3)
            )
            
            # Load weights
            checkpoint = torch.load(CNN_MODEL_PATH, map_location=device)
            cnn_model.load_state_dict(checkpoint['model_state_dict'])
            cnn_model = cnn_model.to(device)
            cnn_model.eval()
            
            logger.info("✅ CNN model loaded successfully")
        else:
            logger.warning(f"⚠️ CNN model not found at: {CNN_MODEL_PATH}")
        
        logger.info("=" * 60)
        logger.info("�️ Sentry is ready to protect your roads!")
        logger.info("=" * 60)
        logger.info(f"📚 Swagger Docs: http://localhost:8000/docs")
        logger.info(f"📖 ReDoc: http://localhost:8000/redoc")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        raise


# ============================================================================
# Utility Functions
# ============================================================================

def download_image(url: str) -> Image.Image:
    """Download image from URL"""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(str(url), headers=headers, timeout=10)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content)).convert('RGB')
        return image
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download image: {str(e)}")


def process_uploaded_file(file: UploadFile) -> Image.Image:
    """Process uploaded file to PIL Image"""
    try:
        contents = file.file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        return image
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")


def run_yolo_detection(image: Image.Image, confidence_threshold: float = 0.25) -> tuple:
    """Run YOLO detection on image"""
    global yolo_model
    
    if yolo_model is None:
        raise HTTPException(status_code=503, detail="YOLO model not loaded")
    
    start_time = time.time()
    results = yolo_model(image, conf=confidence_threshold, verbose=False)
    processing_time = (time.time() - start_time) * 1000
    
    detections = []
    
    if len(results[0].boxes) > 0:
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            
            detection = Detection(
                class_id=class_id,
                class_name=CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class_{class_id}",
                confidence=confidence,
                bounding_box=BoundingBox(
                    x1=float(xyxy[0]),
                    y1=float(xyxy[1]),
                    x2=float(xyxy[2]),
                    y2=float(xyxy[3]),
                    width=float(xyxy[2] - xyxy[0]),
                    height=float(xyxy[3] - xyxy[1])
                )
            )
            detections.append(detection)
    
    return detections, processing_time


def run_cnn_classification(image: Image.Image) -> tuple:
    """Run CNN classification on image"""
    global cnn_model, device
    
    if cnn_model is None:
        raise HTTPException(status_code=503, detail="CNN model not loaded")
    
    import torch
    from torchvision import transforms
    
    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    start_time = time.time()
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = cnn_model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    processing_time = (time.time() - start_time) * 1000
    
    class_id = predicted.item()
    conf = confidence.item()
    
    detection = Detection(
        class_id=class_id,
        class_name=CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class_{class_id}",
        confidence=conf,
        bounding_box=None
    )
    
    return [detection], processing_time


def create_analysis_result(
    detections: List[Detection],
    processing_time: float,
    image: Image.Image,
    model_used: str,
    url: str = None,
    filename: str = None
) -> ImageAnalysisResult:
    """Create analysis result from detections"""
    
    # Get primary class (most confident or most frequent)
    primary_class = None
    if detections:
        # Sort by confidence and get the most confident detection
        sorted_detections = sorted(detections, key=lambda x: x.confidence, reverse=True)
        primary_class = sorted_detections[0].class_name
    
    return ImageAnalysisResult(
        success=True,
        model_used=model_used,
        image_url=str(url) if url else None,
        filename=filename,
        processing_time_ms=round(processing_time, 2),
        image_size={"width": image.width, "height": image.height},
        detections=detections,
        primary_class=primary_class,
        total_detections=len(detections),
        timestamp=datetime.utcnow().isoformat() + "Z"
    )


# ============================================================================
# API Endpoints
# ============================================================================

# ----- Health Endpoints -----

@app.get("/", tags=["Health"], response_model=Dict[str, Any])
async def root():
    """
    Root endpoint - API information
    
    Returns basic API information and links to documentation.
    """
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "description": "🛡️ Sentry - Road Damage Detection API using YOLO and CNN models",
        "documentation": {
            "swagger": "/docs",
            "redoc": "/redoc",
            "openapi": "/openapi.json"
        },
        "endpoints": {
            "health": "/health",
            "detect_url": "/api/v1/detect/url",
            "detect_upload": "/api/v1/detect/upload",
            "classify_url": "/api/v1/classify/url",
            "classify_upload": "/api/v1/classify/upload",
            "analyze_url": "/api/v1/analyze/url",
            "compare_url": "/api/v1/compare/url",
            "models": "/api/v1/models"
        },
        "status": "running",
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }


@app.get("/health", tags=["Health"], response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    
    Returns the health status of the API and loaded models.
    Useful for monitoring and load balancers.
    """
    uptime = time.time() - startup_time if startup_time else 0
    
    return HealthResponse(
        status="healthy",
        version=API_VERSION,
        timestamp=datetime.utcnow().isoformat() + "Z",
        models_loaded={
            "yolo": yolo_model is not None,
            "cnn": cnn_model is not None
        },
        uptime_seconds=round(uptime, 2)
    )


# ----- YOLO Detection Endpoints -----

@app.post("/api/v1/detect/url", tags=["Detection"], response_model=ImageAnalysisResult)
async def detect_from_url(request: URLRequest):
    """
    Detect road damage from image URL using YOLO
    
    Analyzes an image from a URL and returns detected road damages with bounding boxes.
    
    **Parameters:**
    - **url**: URL of the image to analyze
    - **model**: Model to use (default: yolo)
    - **confidence_threshold**: Minimum confidence for detections (default: 0.25)
    
    **Returns:**
    - Detections with class names, confidence scores, and bounding boxes
    """
    try:
        logger.info(f"Processing URL: {request.url}")
        
        # Download image
        image = download_image(str(request.url))
        
        # Run detection
        detections, processing_time = run_yolo_detection(image, request.confidence_threshold)
        
        # Create result
        result = create_analysis_result(
            detections=detections,
            processing_time=processing_time,
            image=image,
            model_used="YOLOv8",
            url=str(request.url)
        )
        
        logger.info(f"Detected {len(detections)} damages in {processing_time:.2f}ms")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/detect/upload", tags=["Detection"], response_model=ImageAnalysisResult)
async def detect_from_upload(
    file: UploadFile = File(..., description="Image file to analyze"),
    confidence_threshold: float = Query(default=0.25, ge=0.1, le=1.0, description="Minimum confidence threshold")
):
    """
    Detect road damage from uploaded image using YOLO
    
    Upload an image file and get detected road damages with bounding boxes.
    
    **Supported formats:** JPEG, PNG, WebP, BMP
    
    **Returns:**
    - Detections with class names, confidence scores, and bounding boxes
    """
    try:
        logger.info(f"Processing uploaded file: {file.filename}")
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Process image
        image = process_uploaded_file(file)
        
        # Run detection
        detections, processing_time = run_yolo_detection(image, confidence_threshold)
        
        # Create result
        result = create_analysis_result(
            detections=detections,
            processing_time=processing_time,
            image=image,
            model_used="YOLOv8",
            filename=file.filename
        )
        
        logger.info(f"Detected {len(detections)} damages in {processing_time:.2f}ms")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/detect/batch", tags=["Detection"], response_model=List[ImageAnalysisResult])
async def detect_batch_from_urls(request: BatchURLRequest):
    """
    Batch detection from multiple image URLs
    
    Analyze up to 10 images from URLs in a single request.
    
    **Parameters:**
    - **urls**: List of image URLs (max 10)
    - **confidence_threshold**: Minimum confidence for detections
    
    **Returns:**
    - List of detection results for each image
    """
    results = []
    
    for url in request.urls:
        try:
            image = download_image(str(url))
            detections, processing_time = run_yolo_detection(image, request.confidence_threshold)
            
            result = create_analysis_result(
                detections=detections,
                processing_time=processing_time,
                image=image,
                model_used="YOLOv8",
                url=str(url)
            )
            results.append(result)
            
        except Exception as e:
            # Add failed result
            results.append(ImageAnalysisResult(
                success=False,
                model_used="YOLOv8",
                image_url=str(url),
                processing_time_ms=0,
                image_size={"width": 0, "height": 0},
                detections=[],
                primary_class=None,
                total_detections=0,
                timestamp=datetime.utcnow().isoformat() + "Z"
            ))
    
    return results


# ----- CNN Classification Endpoints -----

@app.post("/api/v1/classify/url", tags=["Classification"], response_model=ImageAnalysisResult)
async def classify_from_url(request: URLRequest):
    """
    Classify road damage from image URL using CNN
    
    Analyzes an image from a URL and returns the predicted damage class.
    
    **Note:** CNN classification provides a single class prediction without bounding boxes.
    
    **Parameters:**
    - **url**: URL of the image to analyze
    
    **Returns:**
    - Classification result with class name and confidence score
    """
    try:
        logger.info(f"Classifying URL: {request.url}")
        
        # Download image
        image = download_image(str(request.url))
        
        # Run classification
        detections, processing_time = run_cnn_classification(image)
        
        # Create result
        result = create_analysis_result(
            detections=detections,
            processing_time=processing_time,
            image=image,
            model_used="ResNet18-CNN",
            url=str(request.url)
        )
        
        logger.info(f"Classified as {result.primary_class} in {processing_time:.2f}ms")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error classifying image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/classify/upload", tags=["Classification"], response_model=ImageAnalysisResult)
async def classify_from_upload(
    file: UploadFile = File(..., description="Image file to classify")
):
    """
    Classify road damage from uploaded image using CNN
    
    Upload an image file and get the predicted damage class.
    
    **Supported formats:** JPEG, PNG, WebP, BMP
    
    **Returns:**
    - Classification result with class name and confidence score
    """
    try:
        logger.info(f"Classifying uploaded file: {file.filename}")
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Process image
        image = process_uploaded_file(file)
        
        # Run classification
        detections, processing_time = run_cnn_classification(image)
        
        # Create result
        result = create_analysis_result(
            detections=detections,
            processing_time=processing_time,
            image=image,
            model_used="ResNet18-CNN",
            filename=file.filename
        )
        
        logger.info(f"Classified as {result.primary_class} in {processing_time:.2f}ms")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error classifying image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ----- Analysis Endpoints (Combined) -----

@app.post("/api/v1/analyze/url", tags=["Analysis"], response_model=ImageAnalysisResult)
async def analyze_from_url(request: URLRequest):
    """
    Analyze road damage from image URL (auto-select best model)
    
    Analyzes an image using the specified model. YOLO is recommended for detection
    with bounding boxes, CNN for faster classification.
    
    **Parameters:**
    - **url**: URL of the image to analyze
    - **model**: Model to use (yolo, cnn, or both)
    - **confidence_threshold**: Minimum confidence for detections
    
    **Returns:**
    - Analysis result based on selected model
    """
    if request.model == ModelType.YOLO:
        return await detect_from_url(request)
    elif request.model == ModelType.CNN:
        return await classify_from_url(request)
    else:
        # Use YOLO as default for "both" - return YOLO result
        return await detect_from_url(request)


@app.post("/api/v1/compare/url", tags=["Analysis"], response_model=ComparisonResult)
async def compare_models_from_url(request: URLRequest):
    """
    Compare YOLO and CNN results for the same image
    
    Runs both models on the same image and compares their predictions.
    Useful for understanding the differences between detection and classification.
    
    **Parameters:**
    - **url**: URL of the image to analyze
    
    **Returns:**
    - Results from both models and comparison metrics
    """
    try:
        logger.info(f"Comparing models on URL: {request.url}")
        
        # Download image once
        image = download_image(str(request.url))
        
        # Run YOLO detection
        yolo_detections, yolo_time = run_yolo_detection(image, request.confidence_threshold)
        yolo_result = create_analysis_result(
            detections=yolo_detections,
            processing_time=yolo_time,
            image=image,
            model_used="YOLOv8",
            url=str(request.url)
        )
        
        # Run CNN classification
        cnn_detections, cnn_time = run_cnn_classification(image)
        cnn_result = create_analysis_result(
            detections=cnn_detections,
            processing_time=cnn_time,
            image=image,
            model_used="ResNet18-CNN",
            url=str(request.url)
        )
        
        # Compare results
        agreement = yolo_result.primary_class == cnn_result.primary_class
        
        # Recommend model based on confidence
        yolo_conf = max([d.confidence for d in yolo_detections]) if yolo_detections else 0
        cnn_conf = cnn_detections[0].confidence if cnn_detections else 0
        
        recommended = "YOLOv8" if yolo_conf >= cnn_conf else "ResNet18-CNN"
        
        return ComparisonResult(
            yolo_result=yolo_result,
            cnn_result=cnn_result,
            agreement=agreement,
            recommended_model=recommended
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error comparing models: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ----- Model Information Endpoints -----

@app.get("/api/v1/models", tags=["Models"], response_model=List[ModelInfo])
async def get_models():
    """
    Get information about available models
    
    Returns details about all loaded models including accuracy, architecture, and capabilities.
    """
    models = []
    
    if yolo_model is not None:
        models.append(ModelInfo(
            name="YOLOv8",
            type="Object Detection",
            accuracy=81.19,
            description="Real-time object detection with bounding boxes. Can detect multiple damages per image.",
            classes=CLASS_NAMES,
            input_size="640x640",
            inference_time_avg_ms=26.77
        ))
    
    if cnn_model is not None:
        models.append(ModelInfo(
            name="ResNet18-CNN",
            type="Image Classification",
            accuracy=72.28,
            description="Transfer learning-based image classification. Faster but single class per image.",
            classes=CLASS_NAMES,
            input_size="224x224",
            inference_time_avg_ms=4.57
        ))
    
    return models


@app.get("/api/v1/models/comparison", tags=["Models"], response_model=Dict[str, Any])
async def get_model_comparison():
    """
    Get model comparison statistics
    
    Returns detailed comparison between YOLO and CNN models based on test results.
    """
    comparison_path = os.path.join(BASE_DIR, "runs", "model_comparison.json")
    
    if os.path.exists(comparison_path):
        import json
        with open(comparison_path, 'r') as f:
            return json.load(f)
    else:
        return {
            "message": "Comparison data not available",
            "summary": {
                "yolo_accuracy": 81.19,
                "cnn_accuracy": 72.28,
                "best_model": "YOLO",
                "recommendation": "Use YOLO for better accuracy and object localization"
            }
        }


@app.get("/api/v1/classes", tags=["Models"], response_model=Dict[str, Any])
async def get_classes():
    """
    Get information about damage classes
    
    Returns all damage classes that can be detected with descriptions.
    """
    return {
        "classes": [
            {
                "id": i,
                "name": name,
                "description": CLASS_DESCRIPTIONS.get(name, "")
            }
            for i, name in enumerate(CLASS_NAMES)
        ],
        "total_classes": len(CLASS_NAMES)
    }


# ----- Error Handlers -----

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "status_code": exc.status_code,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": str(exc),
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
    )


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    # Get port from environment variable (for Render)
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    
    print("=" * 60)
    print("�️ Starting Sentry - Road Damage Detection")
    print("=" * 60)
    print(f"📍 Server: http://{host}:{port}")
    print(f"📚 Swagger Docs: http://{host}:{port}/docs")
    print(f"📖 ReDoc: http://{host}:{port}/redoc")
    print("=" * 60)
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=False,
        log_level="info"
    )
