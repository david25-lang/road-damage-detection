"""
Project Setup Script

This script helps set up the project after cloning from GitHub.
It creates necessary directories and provides instructions for obtaining models.
"""

import os
from pathlib import Path

# Project root
BASE_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def create_directories():
    """Create required directories"""
    directories = [
        BASE_DIR / "dataset" / "train" / "images",
        BASE_DIR / "dataset" / "train" / "labels",
        BASE_DIR / "dataset" / "val" / "images",
        BASE_DIR / "dataset" / "val" / "labels",
        BASE_DIR / "dataset" / "test" / "images",
        BASE_DIR / "dataset" / "test" / "labels",
        BASE_DIR / "models" / "yolo",
        BASE_DIR / "models" / "cnn",
        BASE_DIR / "runs",
    ]
    
    for dir_path in directories:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {dir_path.relative_to(BASE_DIR)}")

def check_models():
    """Check if models exist"""
    yolo_path = BASE_DIR / "models" / "yolo" / "best.pt"
    cnn_path = BASE_DIR / "models" / "cnn" / "best_model.pth"
    
    print("\n" + "=" * 50)
    print("MODEL STATUS")
    print("=" * 50)
    
    if yolo_path.exists():
        size_mb = yolo_path.stat().st_size / (1024 * 1024)
        print(f"✓ YOLO model found ({size_mb:.1f} MB)")
    else:
        print("✗ YOLO model NOT found")
        print(f"  → Place best.pt in: {yolo_path.relative_to(BASE_DIR)}")
    
    if cnn_path.exists():
        size_mb = cnn_path.stat().st_size / (1024 * 1024)
        print(f"✓ CNN model found ({size_mb:.1f} MB)")
    else:
        print("✗ CNN model NOT found")
        print(f"  → Place best_model.pth in: {cnn_path.relative_to(BASE_DIR)}")
    
    return yolo_path.exists() and cnn_path.exists()

def check_dataset():
    """Check if dataset exists"""
    train_images = BASE_DIR / "dataset" / "train" / "images"
    
    print("\n" + "=" * 50)
    print("DATASET STATUS")
    print("=" * 50)
    
    if train_images.exists() and any(train_images.iterdir()):
        count = len(list(train_images.glob("*.jpg"))) + len(list(train_images.glob("*.png")))
        print(f"✓ Training images found ({count} images)")
        return True
    else:
        print("✗ Dataset NOT found")
        print("  → Add images to dataset/train/images/")
        print("  → Add labels to dataset/train/labels/")
        return False

def main():
    print("=" * 50)
    print("ROAD DAMAGE DETECTION - PROJECT SETUP")
    print("=" * 50)
    
    # Create directories
    print("\nCreating directories...")
    create_directories()
    
    # Check models
    models_ok = check_models()
    
    # Check dataset
    dataset_ok = check_dataset()
    
    # Summary
    print("\n" + "=" * 50)
    print("SETUP SUMMARY")
    print("=" * 50)
    
    if models_ok and dataset_ok:
        print("✓ All components ready!")
        print("\nTo start the API:")
        print("  python -m uvicorn api.main:app --reload")
    else:
        print("\n⚠ Missing components:")
        if not models_ok:
            print("  - Download trained models from release/drive")
        if not dataset_ok:
            print("  - Add dataset for training (optional for API)")
        
        print("\nThe API can still run if models are present.")

if __name__ == "__main__":
    main()
