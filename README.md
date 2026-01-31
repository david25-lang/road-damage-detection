# �️ Sentry - Road Damage Detection System

> **Final Year Project** - Automated Road Damage Detection using Deep Learning

A comprehensive computer vision system for detecting and classifying road damage (potholes, cracks, and general road deterioration) using YOLOv8 object detection and ResNet18 CNN classification models.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Dataset](#-dataset)
- [Models](#-models)
  - [YOLOv8 Object Detection](#yolov8-object-detection)
  - [ResNet18 CNN Classification](#resnet18-cnn-classification)
  - [Model Comparison](#model-comparison)
- [Training](#-training)
- [API Documentation](#-api-documentation)
- [Deployment](#-deployment)
- [Results](#-results)
- [Usage Examples](#-usage-examples)

---

## 🎯 Overview

**Sentry** is an end-to-end road damage detection system that:

1. **Detects** road damage using YOLOv8 object detection
2. **Classifies** road images using ResNet18 CNN
3. **Compares** both models for optimal results
4. **Serves** predictions via a professional REST API

### Problem Statement

Road maintenance is crucial for public safety and infrastructure longevity. Manual inspection of roads is:
- Time-consuming
- Expensive
- Inconsistent

Sentry automates road damage detection using deep learning, enabling faster and more accurate assessments.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Dual Model Architecture** | YOLOv8 for detection + CNN for classification |
| 📊 **Model Comparison** | Compare both models side-by-side |
| 🌐 **REST API** | Professional FastAPI with Swagger docs |
| 📱 **URL-based Analysis** | Analyze images from URLs |
| 📁 **File Upload** | Upload images directly |
| ⚡ **Batch Processing** | Process multiple images at once |
| 🚀 **Render Deployment** | Ready for cloud deployment |

---

## 📁 Project Structure

```
sentry/
├── 📁 api/                     # REST API
│   ├── main.py                 # FastAPI application
│   └── requirements.txt        # API dependencies
│
├── 📁 configs/                 # Configuration files
│   └── yolo_config.yaml        # YOLO training config
│
├── 📁 dataset/                 # Training data
│   ├── images/                 # Raw images
│   ├── labels/                 # YOLO format labels
│   ├── train/                  # Training split (80%)
│   │   ├── images/
│   │   └── labels/
│   ├── val/                    # Validation split (10%)
│   │   ├── images/
│   │   └── labels/
│   └── test/                   # Test split (10%)
│       ├── images/
│       └── labels/
│
├── 📁 models/                  # Trained model weights
│   ├── yolo/
│   │   └── best.pt             # Best YOLO model
│   └── cnn/
│       └── best_model.pth      # Best CNN model
│
├── 📁 runs/                    # Training outputs
│   ├── road_damage_detection/  # YOLO training results
│   │   ├── weights/            # Model checkpoints
│   │   ├── results.csv         # Training metrics
│   │   ├── confusion_matrix.png
│   │   └── results.png         # Training curves
│   └── cnn_classification/     # CNN training results
│       ├── best_model.pth
│       └── training_history.json
│
├── 📁 scripts/                 # Training & utility scripts
│   ├── train_yolo.py           # YOLO training script
│   ├── train_cnn.py            # CNN training script
│   ├── compare_models.py       # Model comparison
│   └── split_dataset.py        # Dataset splitting
│
├── requirements.txt            # Project dependencies
├── render.yaml                 # Render deployment config
├── Procfile                    # Process file for deployment
├── build.sh                    # Build script
└── README.md                   # This file
```

---

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager
- GPU (recommended) or CPU

### Setup

```bash
# Clone the repository
git clone https://github.com/david25-lang/finalyearproject.git
cd finalyearproject

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the server
sentry
```

---

## 📊 Dataset

### Overview

The dataset contains road images with annotations for three damage classes:

| Class ID | Class Name | Description |
|----------|------------|-------------|
| 0 | **Pothole** | Holes or depressions in the road surface |
| 1 | **Crack** | Linear fractures or breaks in the pavement |
| 2 | **Road Damage** | General deterioration or damage |

### Dataset Split

| Split | Images | Percentage |
|-------|--------|------------|
| Training | 1,607 | 80% |
| Validation | 200 | 10% |
| Test | 202 | 10% |
| **Total** | **2,009** | **100%** |

### Data Format

- **Images**: JPEG/PNG format
- **Labels**: YOLO format (class x_center y_center width height)

### Splitting the Dataset

```bash
python scripts/split_dataset.py
```

---

## 🤖 Models

### YOLOv8 Object Detection

**Architecture**: YOLOv8n (nano version)

YOLOv8 is used for **object detection**, which means it:
- Locates damage in images with bounding boxes
- Can detect multiple damages in a single image
- Provides spatial information about damage location

#### Training Configuration

| Parameter | Value |
|-----------|-------|
| Base Model | YOLOv8n (pretrained) |
| Epochs | 100 |
| Batch Size | 8 |
| Image Size | 640×640 |
| Optimizer | SGD |
| Early Stopping | 20 epochs patience |

#### Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | 81.19% |
| **mAP50** | 0.459 |
| **mAP50-95** | 0.232 |
| **Precision** | 0.557 |
| **Recall** | 0.432 |
| **Inference Time** | ~27ms |

---

### ResNet18 CNN Classification

**Architecture**: ResNet18 with custom classification head

The CNN is used for **image classification**, which means it:
- Classifies the entire image into a damage category
- Faster inference than object detection
- Simpler output (one class per image)

#### Model Architecture

```
ResNet18 (pretrained on ImageNet)
    └── Custom Classification Head
        ├── Linear(512, 256)
        ├── ReLU
        ├── Dropout(0.5)
        └── Linear(256, 3)  # 3 classes
```

#### Training Configuration

| Parameter | Value |
|-----------|-------|
| Base Model | ResNet18 (pretrained) |
| Epochs | 50 |
| Batch Size | 16 |
| Image Size | 224×224 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |

#### Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | 72.28% |
| **Inference Time** | ~5ms |

---

### Model Comparison

| Metric | YOLOv8 | CNN | Winner |
|--------|--------|-----|--------|
| **Accuracy** | 81.19% | 72.28% | 🏆 YOLO |
| **Inference Speed** | ~27ms | ~5ms | 🏆 CNN |
| **Localization** | ✅ Yes | ❌ No | 🏆 YOLO |
| **Multi-detection** | ✅ Yes | ❌ No | 🏆 YOLO |
| **Model Size** | 6.2MB | 45MB | 🏆 YOLO |

**Recommendation**: Use **YOLOv8** for most applications due to higher accuracy and localization capabilities.

---

## 🏋️ Training

### Train YOLOv8

```bash
python scripts/train_yolo.py
```

Training parameters can be adjusted in `scripts/train_yolo.py`:
- `EPOCHS`: Number of training epochs
- `BATCH_SIZE`: Batch size (reduce if out of memory)
- `IMG_SIZE`: Input image size

### Train CNN

```bash
python scripts/train_cnn.py
```

### Compare Models

```bash
python scripts/compare_models.py
```

This generates a detailed comparison report and saves results to `runs/model_comparison.json`.

---

## 🌐 API Documentation

### Starting the API

```bash
# Quick start (recommended)
sentry

# Or manually
./start.sh

# Or from project root
python3 -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/docs` | GET | Swagger documentation |
| `/redoc` | GET | ReDoc documentation |

#### Detection Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/detect/url` | POST | YOLO detection from URL |
| `/api/v1/detect/upload` | POST | YOLO detection from file upload |
| `/api/v1/detect/batch` | POST | Batch URL detection |

#### Classification Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/classify/url` | POST | CNN classification from URL |
| `/api/v1/classify/upload` | POST | CNN classification from file upload |

#### Analysis Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/analyze/url` | POST | Auto-select best model |
| `/api/v1/compare/url` | POST | Compare both models |

#### Model Information

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/models` | GET | Model information |
| `/api/v1/models/comparison` | GET | Model comparison stats |
| `/api/v1/classes` | GET | Damage class information |

### Interactive Documentation

Once the API is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 🚀 Deployment

### Deploy to Render

1. Push your code to GitHub
2. Create a new Web Service on [Render](https://render.com)
3. Connect your GitHub repository
4. Render will auto-detect `render.yaml` and deploy

### Manual Deployment

```bash
# Build
pip install -r requirements.txt

# Run
gunicorn -w 4 -k uvicorn.workers.UvicornWorker api.main:app
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `PORT` | Server port | 8000 |
| `HOST` | Server host | 0.0.0.0 |

---

## 📈 Results

### Training Metrics

#### YOLO Training Curves

Training was conducted for 100 epochs with the following results:

- Best model saved at epoch with lowest validation loss
- Early stopping prevented overfitting
- Final mAP50: 0.459

#### CNN Training History

- Training accuracy: 85.3%
- Validation accuracy: 72.28%
- Best model saved based on validation accuracy

### Sample Detections

The YOLO model successfully detects:
- ✅ Potholes with accurate bounding boxes
- ✅ Cracks along road surfaces
- ✅ General road damage areas

---

## 💻 Usage Examples

### Python SDK Usage

```python
import requests

# Detect from URL
response = requests.post(
    "http://localhost:8000/api/v1/detect/url",
    json={
        "url": "https://example.com/road_image.jpg",
        "confidence_threshold": 0.25
    }
)
result = response.json()
print(f"Detected {result['total_detections']} damages")
```

### cURL Examples

```bash
# Health check
curl http://localhost:8000/health

# Detect from URL
curl -X POST http://localhost:8000/api/v1/detect/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/road.jpg"}'

# Compare models
curl -X POST http://localhost:8000/api/v1/compare/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/road.jpg"}'
```

### JavaScript/Frontend Usage

```javascript
// Detect road damage from URL
const response = await fetch('http://localhost:8000/api/v1/detect/url', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    url: 'https://example.com/road_image.jpg',
    confidence_threshold: 0.25
  })
});

const result = await response.json();
console.log(`Primary damage type: ${result.primary_class}`);
```

---

## 🛠️ Technologies Used

| Category | Technology |
|----------|------------|
| **Deep Learning** | PyTorch, Ultralytics YOLOv8 |
| **Computer Vision** | OpenCV, Pillow |
| **API Framework** | FastAPI, Uvicorn |
| **Data Science** | NumPy, Scikit-learn |
| **Deployment** | Render, Docker |

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👤 Author

**Final Year Project**

- GitHub: [@david25-lang](https://github.com/david25-lang)

---

## 🙏 Acknowledgments

- YOLOv8 by Ultralytics
- PyTorch team for the deep learning framework
- FastAPI for the excellent web framework
- The open-source community

---

<p align="center">
  🛡️ <strong>Sentry</strong> - Made with ❤️ for Final Year Project
</p>
