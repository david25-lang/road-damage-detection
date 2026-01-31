"""
YOLOv8 Training Script for Road Damage Detection

This script trains a YOLOv8 model on the pothole/road damage dataset.
Run from project root: python scripts/train_yolo.py
"""

from ultralytics import YOLO
import torch
import os

# Configuration - Use relative paths from project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CONFIG = os.path.join(BASE_DIR, "configs", "yolo_config.yaml")
OUTPUT_DIR = os.path.join(BASE_DIR, "runs")

# Training parameters
EPOCHS = 100
BATCH_SIZE = 16  # Adjust based on your GPU memory
IMG_SIZE = 640
MODEL = "yolov8n.pt"  # Options: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt

def main():
    # Check for GPU availability
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load a pretrained YOLO model
    print(f"\nLoading model: {MODEL}")
    model = YOLO(MODEL)
    
    # Train the model
    print(f"\nStarting training...")
    print(f"  - Epochs: {EPOCHS}")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Image size: {IMG_SIZE}")
    print(f"  - Data config: {DATA_CONFIG}")
    print(f"  - Output directory: {OUTPUT_DIR}")
    
    results = model.train(
        data=DATA_CONFIG,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=device,
        project=OUTPUT_DIR,
        name="road_damage_detection",
        patience=20,  # Early stopping patience
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        plots=True,
        verbose=True,
        # Data augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
    )
    
    print("\n" + "=" * 50)
    print("Training complete!")
    print("=" * 50)
    
    # Validate the model
    print("\nRunning validation...")
    val_results = model.val()
    
    # Export the model
    print("\nExporting model to ONNX format...")
    model.export(format="onnx")
    
    print(f"\nResults saved to: {OUTPUT_DIR}/road_damage_detection")
    print("Best model: best.pt")
    print("Last model: last.pt")

if __name__ == "__main__":
    main()
