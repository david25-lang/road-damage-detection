#!/bin/bash
# Build script for Render deployment

echo "Installing dependencies..."
pip install --upgrade pip
pip install -r api/requirements.txt

echo "Creating model directories..."
mkdir -p models/yolo
mkdir -p models/cnn

echo "Downloading YOLO model..."
# TODO: Replace with your actual model URL (Google Drive, Hugging Face, etc.)
# curl -L "YOUR_YOLO_MODEL_URL" -o models/yolo/best.pt
wget -O models/yolo/best.pt "YOUR_YOLO_MODEL_URL"

echo "Downloading CNN model..."
# TODO: Replace with your actual model URL
# curl -L "YOUR_CNN_MODEL_URL" -o models/cnn/best_model.pth
wget -O models/cnn/best_model.pth "YOUR_CNN_MODEL_URL"

echo "Build completed!"
