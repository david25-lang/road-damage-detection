"""
Dataset Splitting Script for YOLO Training

This script:
1. Scans the images folder for all images
2. Splits into train (80%), validation (10%), and test (10%)
3. Creates proper folder structure for YOLOv8 training

Run from project root: python scripts/split_dataset.py
"""

import os
import random
import shutil
from pathlib import Path

# Set random seed for reproducibility
random.seed(42)

# Define paths - Use relative paths from project root
BASE_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = BASE_DIR / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_DIR = DATASET_DIR / "labels"

# Output directories
TRAIN_IMAGES_DIR = DATASET_DIR / "train" / "images"
TRAIN_LABELS_DIR = DATASET_DIR / "train" / "labels"
VAL_IMAGES_DIR = DATASET_DIR / "val" / "images"
VAL_LABELS_DIR = DATASET_DIR / "val" / "labels"
TEST_IMAGES_DIR = DATASET_DIR / "test" / "images"
TEST_LABELS_DIR = DATASET_DIR / "test" / "labels"

# Image extensions to look for
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

def get_image_files(directory):
    """Get all image files from a directory"""
    images = []
    for file in directory.iterdir():
        if file.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(file)
    return sorted(images)

def create_directories():
    """Create train/val/test directories"""
    for dir_path in [TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR, 
                     VAL_IMAGES_DIR, VAL_LABELS_DIR,
                     TEST_IMAGES_DIR, TEST_LABELS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created: {dir_path}")

def copy_files(image_files, dest_images_dir, dest_labels_dir):
    """Copy image and corresponding label files to destination"""
    copied = 0
    for img_path in image_files:
        # Copy image
        dest_img = dest_images_dir / img_path.name
        shutil.copy2(img_path, dest_img)
        
        # Copy label if exists
        label_name = img_path.stem + ".txt"
        label_path = LABELS_DIR / label_name
        if label_path.exists():
            dest_label = dest_labels_dir / label_name
            shutil.copy2(label_path, dest_label)
            copied += 1
    return copied

def split_dataset(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """Split dataset into train, validation, and test sets"""
    
    # Get all images
    all_images = get_image_files(IMAGES_DIR)
    print(f"Found {len(all_images)} images in images folder")
    
    # Filter to only include images with labels
    labeled_images = []
    for img in all_images:
        label_name = img.stem + ".txt"
        if (LABELS_DIR / label_name).exists():
            labeled_images.append(img)
    
    print(f"Found {len(labeled_images)} images with labels")
    
    # Shuffle images
    random.shuffle(labeled_images)
    
    # Calculate split indices
    total = len(labeled_images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_set = labeled_images[:train_end]
    val_set = labeled_images[train_end:val_end]
    test_set = labeled_images[val_end:]
    
    print(f"\nSplit results:")
    print(f"  Training set: {len(train_set)} images ({train_ratio*100:.0f}%)")
    print(f"  Validation set: {len(val_set)} images ({val_ratio*100:.0f}%)")
    print(f"  Test set: {len(test_set)} images ({test_ratio*100:.0f}%)")
    
    # Create directories
    print("\nCreating directories...")
    create_directories()
    
    # Copy files
    print("\nCopying files...")
    print(f"Copying {len(train_set)} training samples...")
    copy_files(train_set, TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR)
    
    print(f"Copying {len(val_set)} validation samples...")
    copy_files(val_set, VAL_IMAGES_DIR, VAL_LABELS_DIR)
    
    print(f"Copying {len(test_set)} test samples...")
    copy_files(test_set, TEST_IMAGES_DIR, TEST_LABELS_DIR)
    
    return train_set, val_set, test_set

if __name__ == "__main__":
    print("=" * 50)
    print("Dataset Splitting for YOLO Training")
    print("=" * 50)
    
    # Verify directories exist
    if not IMAGES_DIR.exists():
        print(f"Error: Images directory not found: {IMAGES_DIR}")
        exit(1)
    if not LABELS_DIR.exists():
        print(f"Error: Labels directory not found: {LABELS_DIR}")
        exit(1)
    
    # Split the dataset (80% train, 10% val, 10% test)
    train_set, val_set, test_set = split_dataset(
        train_ratio=0.8, 
        val_ratio=0.1, 
        test_ratio=0.1
    )
    
    print("\n" + "=" * 50)
    print("Dataset splitting complete!")
    print("=" * 50)
    print(f"\nDataset structure created:")
    print(f"  - dataset/train/images/ ({len(train_set)} images)")
    print(f"  - dataset/train/labels/")
    print(f"  - dataset/val/images/ ({len(val_set)} images)")
    print(f"  - dataset/val/labels/")
    print(f"  - dataset/test/images/ ({len(test_set)} images)")
    print(f"  - dataset/test/labels/")
