"""
Model Comparison: YOLO vs CNN for Road Damage Detection

This script compares the performance of YOLOv8 (object detection) and 
CNN (image classification) models on the road damage test dataset.
Run from project root: python scripts/compare_models.py
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import numpy as np
from collections import defaultdict
from ultralytics import YOLO
import json
import time
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Configuration - Use relative paths from project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Model paths - Try new clean structure first, then fallback
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolo", "best.pt")
CNN_MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn", "best_model.pth")

if not os.path.exists(YOLO_MODEL_PATH):
    YOLO_MODEL_PATH = os.path.join(BASE_DIR, "runs", "road_damage_detection", "weights", "best.pt")
if not os.path.exists(CNN_MODEL_PATH):
    CNN_MODEL_PATH = os.path.join(BASE_DIR, "runs", "cnn_classification", "best_model.pth")

# Class names
CLASS_NAMES = ['pothole', 'crack', 'road_damage']
IMG_SIZE_CNN = 224


class TestDataset(Dataset):
    """Test Dataset for evaluation"""
    
    def __init__(self, images_dir, labels_dir, transform=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.samples = []
        
        image_files = [f for f in os.listdir(images_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_file in image_files:
            img_path = os.path.join(images_dir, img_file)
            label_file = os.path.splitext(img_file)[0] + '.txt'
            label_path = os.path.join(labels_dir, label_file)
            
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                if lines:
                    class_counts = defaultdict(int)
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            class_counts[class_id] += 1
                    
                    primary_class = max(class_counts, key=class_counts.get)
                    self.samples.append((img_path, primary_class, img_file))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label, filename = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, img_path


def get_cnn_model(num_classes=3):
    """Load CNN model architecture"""
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes)
    )
    return model


def evaluate_cnn(model, dataloader, device):
    """Evaluate CNN model"""
    model.eval()
    predictions = []
    labels = []
    inference_times = []
    
    with torch.no_grad():
        for images, targets, _ in dataloader:
            images = images.to(device)
            
            start_time = time.time()
            outputs = model(images)
            inference_time = (time.time() - start_time) / images.size(0)
            inference_times.append(inference_time)
            
            _, preds = outputs.max(1)
            predictions.extend(preds.cpu().numpy())
            labels.extend(targets.numpy())
    
    return predictions, labels, np.mean(inference_times) * 1000  # ms


def evaluate_yolo(model, test_images_dir, test_labels_dir):
    """Evaluate YOLO model for classification comparison"""
    predictions = []
    labels = []
    inference_times = []
    
    image_files = [f for f in os.listdir(test_images_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    for img_file in image_files:
        img_path = os.path.join(test_images_dir, img_file)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(test_labels_dir, label_file)
        
        if not os.path.exists(label_path):
            continue
        
        # Get ground truth
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            continue
        
        class_counts = defaultdict(int)
        for line in lines:
            parts = line.strip().split()
            if parts:
                class_id = int(parts[0])
                class_counts[class_id] += 1
        
        true_class = max(class_counts, key=class_counts.get)
        labels.append(true_class)
        
        # Get YOLO prediction
        start_time = time.time()
        results = model(img_path, verbose=False)
        inference_time = time.time() - start_time
        inference_times.append(inference_time)
        
        # Get predicted class (most confident or most frequent)
        if len(results[0].boxes) > 0:
            pred_classes = results[0].boxes.cls.cpu().numpy()
            pred_counts = defaultdict(int)
            for cls in pred_classes:
                pred_counts[int(cls)] += 1
            pred_class = max(pred_counts, key=pred_counts.get)
        else:
            # No detection - predict most common class (crack)
            pred_class = 1
        
        predictions.append(pred_class)
    
    return predictions, labels, np.mean(inference_times) * 1000  # ms


def calculate_metrics(predictions, labels, class_names):
    """Calculate evaluation metrics"""
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    # Overall accuracy
    accuracy = np.mean(predictions == labels) * 100
    
    # Per-class metrics
    class_metrics = {}
    for i, name in enumerate(class_names):
        mask = labels == i
        if mask.sum() > 0:
            class_acc = np.mean(predictions[mask] == labels[mask]) * 100
            
            # Precision, Recall, F1 for this class
            tp = np.sum((predictions == i) & (labels == i))
            fp = np.sum((predictions == i) & (labels != i))
            fn = np.sum((predictions != i) & (labels == i))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            class_metrics[name] = {
                'accuracy': class_acc,
                'precision': precision * 100,
                'recall': recall * 100,
                'f1_score': f1 * 100,
                'support': int(mask.sum())
            }
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions, labels=range(len(class_names)))
    
    return accuracy, class_metrics, cm


def print_comparison_report(yolo_results, cnn_results, class_names):
    """Print comprehensive comparison report"""
    
    print("\n" + "="*80)
    print("                    MODEL COMPARISON REPORT")
    print("                 YOLO vs CNN for Road Damage Detection")
    print("="*80)
    
    # Overall Performance
    print("\n" + "-"*80)
    print("                         OVERALL PERFORMANCE")
    print("-"*80)
    print(f"{'Metric':<30} {'YOLO':<20} {'CNN':<20} {'Winner':<10}")
    print("-"*80)
    
    yolo_acc = yolo_results['accuracy']
    cnn_acc = cnn_results['accuracy']
    winner = "YOLO ✓" if yolo_acc > cnn_acc else ("CNN ✓" if cnn_acc > yolo_acc else "TIE")
    print(f"{'Accuracy (%)':<30} {yolo_acc:<20.2f} {cnn_acc:<20.2f} {winner:<10}")
    
    yolo_time = yolo_results['inference_time']
    cnn_time = cnn_results['inference_time']
    winner = "YOLO ✓" if yolo_time < cnn_time else ("CNN ✓" if cnn_time < yolo_time else "TIE")
    print(f"{'Inference Time (ms/image)':<30} {yolo_time:<20.2f} {cnn_time:<20.2f} {winner:<10}")
    
    # Calculate average F1 scores
    yolo_f1_avg = np.mean([m['f1_score'] for m in yolo_results['class_metrics'].values()])
    cnn_f1_avg = np.mean([m['f1_score'] for m in cnn_results['class_metrics'].values()])
    winner = "YOLO ✓" if yolo_f1_avg > cnn_f1_avg else ("CNN ✓" if cnn_f1_avg > yolo_f1_avg else "TIE")
    print(f"{'Average F1-Score (%)':<30} {yolo_f1_avg:<20.2f} {cnn_f1_avg:<20.2f} {winner:<10}")
    
    # Per-Class Performance
    print("\n" + "-"*80)
    print("                         PER-CLASS ACCURACY (%)")
    print("-"*80)
    print(f"{'Class':<20} {'YOLO':<15} {'CNN':<15} {'Winner':<10} {'Support':<10}")
    print("-"*80)
    
    for name in class_names:
        yolo_class_acc = yolo_results['class_metrics'].get(name, {}).get('accuracy', 0)
        cnn_class_acc = cnn_results['class_metrics'].get(name, {}).get('accuracy', 0)
        support = yolo_results['class_metrics'].get(name, {}).get('support', 0)
        winner = "YOLO ✓" if yolo_class_acc > cnn_class_acc else ("CNN ✓" if cnn_class_acc > yolo_class_acc else "TIE")
        print(f"{name:<20} {yolo_class_acc:<15.2f} {cnn_class_acc:<15.2f} {winner:<10} {support:<10}")
    
    # Per-Class Precision
    print("\n" + "-"*80)
    print("                         PER-CLASS PRECISION (%)")
    print("-"*80)
    print(f"{'Class':<20} {'YOLO':<15} {'CNN':<15} {'Winner':<10}")
    print("-"*80)
    
    for name in class_names:
        yolo_prec = yolo_results['class_metrics'].get(name, {}).get('precision', 0)
        cnn_prec = cnn_results['class_metrics'].get(name, {}).get('precision', 0)
        winner = "YOLO ✓" if yolo_prec > cnn_prec else ("CNN ✓" if cnn_prec > yolo_prec else "TIE")
        print(f"{name:<20} {yolo_prec:<15.2f} {cnn_prec:<15.2f} {winner:<10}")
    
    # Per-Class Recall
    print("\n" + "-"*80)
    print("                         PER-CLASS RECALL (%)")
    print("-"*80)
    print(f"{'Class':<20} {'YOLO':<15} {'CNN':<15} {'Winner':<10}")
    print("-"*80)
    
    for name in class_names:
        yolo_rec = yolo_results['class_metrics'].get(name, {}).get('recall', 0)
        cnn_rec = cnn_results['class_metrics'].get(name, {}).get('recall', 0)
        winner = "YOLO ✓" if yolo_rec > cnn_rec else ("CNN ✓" if cnn_rec > yolo_rec else "TIE")
        print(f"{name:<20} {yolo_rec:<15.2f} {cnn_rec:<15.2f} {winner:<10}")
    
    # Per-Class F1 Score
    print("\n" + "-"*80)
    print("                         PER-CLASS F1-SCORE (%)")
    print("-"*80)
    print(f"{'Class':<20} {'YOLO':<15} {'CNN':<15} {'Winner':<10}")
    print("-"*80)
    
    for name in class_names:
        yolo_f1 = yolo_results['class_metrics'].get(name, {}).get('f1_score', 0)
        cnn_f1 = cnn_results['class_metrics'].get(name, {}).get('f1_score', 0)
        winner = "YOLO ✓" if yolo_f1 > cnn_f1 else ("CNN ✓" if cnn_f1 > yolo_f1 else "TIE")
        print(f"{name:<20} {yolo_f1:<15.2f} {cnn_f1:<15.2f} {winner:<10}")
    
    # Confusion Matrices
    print("\n" + "-"*80)
    print("                         CONFUSION MATRIX - YOLO")
    print("-"*80)
    print(f"{'Predicted →':<15}", end="")
    for name in class_names:
        print(f"{name[:10]:<12}", end="")
    print()
    print("-"*80)
    for i, name in enumerate(class_names):
        print(f"{name:<15}", end="")
        for j in range(len(class_names)):
            print(f"{yolo_results['confusion_matrix'][i][j]:<12}", end="")
        print()
    
    print("\n" + "-"*80)
    print("                         CONFUSION MATRIX - CNN")
    print("-"*80)
    print(f"{'Predicted →':<15}", end="")
    for name in class_names:
        print(f"{name[:10]:<12}", end="")
    print()
    print("-"*80)
    for i, name in enumerate(class_names):
        print(f"{name:<15}", end="")
        for j in range(len(class_names)):
            print(f"{cnn_results['confusion_matrix'][i][j]:<12}", end="")
        print()
    
    # Model Characteristics
    print("\n" + "-"*80)
    print("                         MODEL CHARACTERISTICS")
    print("-"*80)
    print(f"{'Characteristic':<35} {'YOLO':<25} {'CNN':<25}")
    print("-"*80)
    print(f"{'Model Type':<35} {'Object Detection':<25} {'Image Classification':<25}")
    print(f"{'Architecture':<35} {'YOLOv8n':<25} {'ResNet18 (Transfer)':<25}")
    print(f"{'Can Detect Multiple Objects':<35} {'Yes ✓':<25} {'No':<25}")
    print(f"{'Provides Bounding Boxes':<35} {'Yes ✓':<25} {'No':<25}")
    print(f"{'Simpler to Train':<35} {'No':<25} {'Yes ✓':<25}")
    
    # Final Summary
    print("\n" + "="*80)
    print("                              FINAL SUMMARY")
    print("="*80)
    
    yolo_wins = 0
    cnn_wins = 0
    
    # Count wins
    if yolo_acc > cnn_acc:
        yolo_wins += 1
    elif cnn_acc > yolo_acc:
        cnn_wins += 1
    
    if yolo_time < cnn_time:
        yolo_wins += 1
    elif cnn_time < yolo_time:
        cnn_wins += 1
    
    if yolo_f1_avg > cnn_f1_avg:
        yolo_wins += 1
    elif cnn_f1_avg > yolo_f1_avg:
        cnn_wins += 1
    
    for name in class_names:
        yolo_f1 = yolo_results['class_metrics'].get(name, {}).get('f1_score', 0)
        cnn_f1 = cnn_results['class_metrics'].get(name, {}).get('f1_score', 0)
        if yolo_f1 > cnn_f1:
            yolo_wins += 1
        elif cnn_f1 > yolo_f1:
            cnn_wins += 1
    
    print(f"\n  YOLO Wins: {yolo_wins}")
    print(f"  CNN Wins:  {cnn_wins}")
    
    if yolo_wins > cnn_wins:
        best_model = "YOLO"
        print(f"\n  🏆 BEST MODEL: YOLO (YOLOv8)")
    elif cnn_wins > yolo_wins:
        best_model = "CNN"
        print(f"\n  🏆 BEST MODEL: CNN (ResNet18)")
    else:
        best_model = "TIE"
        print(f"\n  🏆 RESULT: TIE - Both models perform similarly")
    
    print("\n  RECOMMENDATION:")
    print("  " + "-"*60)
    if best_model == "YOLO":
        print("  • Use YOLO if you need to detect multiple damages per image")
        print("  • Use YOLO if bounding box localization is required")
        print("  • YOLO provides better object detection capabilities")
    elif best_model == "CNN":
        print("  • Use CNN for simpler classification tasks")
        print("  • CNN is lighter and faster for single-class predictions")
        print("  • Easier to deploy and integrate into applications")
    else:
        print("  • Both models are viable options for this task")
        print("  • Choose YOLO for detection, CNN for classification")
    
    print("\n" + "="*80)
    
    return best_model


def main():
    print("\n" + "="*80)
    print("              LOADING MODELS AND PREPARING TEST DATA")
    print("="*80)
    
    # Device configuration
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    
    # Test data paths
    test_images_dir = os.path.join(DATASET_DIR, "test", "images")
    test_labels_dir = os.path.join(DATASET_DIR, "test", "labels")
    
    # Check if test folder exists
    if not os.path.exists(test_images_dir):
        print(f"Test images not found at {test_images_dir}")
        print("Using validation set for comparison...")
        test_images_dir = os.path.join(DATASET_DIR, "val", "images")
        test_labels_dir = os.path.join(DATASET_DIR, "val", "labels")
    
    print(f"Test images: {test_images_dir}")
    print(f"Test labels: {test_labels_dir}")
    
    # ===================== YOLO EVALUATION =====================
    print("\n" + "-"*80)
    print("Evaluating YOLO Model...")
    print("-"*80)
    
    # Load YOLO model
    print(f"Loading YOLO model from: {YOLO_MODEL_PATH}")
    yolo_model = YOLO(YOLO_MODEL_PATH)
    
    # Evaluate YOLO
    yolo_preds, yolo_labels, yolo_time = evaluate_yolo(
        yolo_model, test_images_dir, test_labels_dir
    )
    
    yolo_accuracy, yolo_class_metrics, yolo_cm = calculate_metrics(
        yolo_preds, yolo_labels, CLASS_NAMES
    )
    
    print(f"YOLO Accuracy: {yolo_accuracy:.2f}%")
    print(f"YOLO Inference Time: {yolo_time:.2f} ms/image")
    
    yolo_results = {
        'accuracy': yolo_accuracy,
        'class_metrics': yolo_class_metrics,
        'confusion_matrix': yolo_cm,
        'inference_time': yolo_time
    }
    
    # ===================== CNN EVALUATION =====================
    print("\n" + "-"*80)
    print("Evaluating CNN Model...")
    print("-"*80)
    
    # Load CNN model
    print(f"Loading CNN model from: {CNN_MODEL_PATH}")
    cnn_model = get_cnn_model(num_classes=3)
    checkpoint = torch.load(CNN_MODEL_PATH, map_location=device)
    cnn_model.load_state_dict(checkpoint['model_state_dict'])
    cnn_model = cnn_model.to(device)
    cnn_model.eval()
    
    # Prepare test data for CNN
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE_CNN, IMG_SIZE_CNN)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    test_dataset = TestDataset(
        images_dir=test_images_dir,
        labels_dir=test_labels_dir,
        transform=test_transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Evaluate CNN
    cnn_preds, cnn_labels, cnn_time = evaluate_cnn(cnn_model, test_loader, device)
    
    cnn_accuracy, cnn_class_metrics, cnn_cm = calculate_metrics(
        cnn_preds, cnn_labels, CLASS_NAMES
    )
    
    print(f"CNN Accuracy: {cnn_accuracy:.2f}%")
    print(f"CNN Inference Time: {cnn_time:.2f} ms/image")
    
    cnn_results = {
        'accuracy': cnn_accuracy,
        'class_metrics': cnn_class_metrics,
        'confusion_matrix': cnn_cm,
        'inference_time': cnn_time
    }
    
    # ===================== COMPARISON REPORT =====================
    best_model = print_comparison_report(yolo_results, cnn_results, CLASS_NAMES)
    
    # Save comparison results
    comparison_results = {
        'yolo': {
            'accuracy': yolo_accuracy,
            'inference_time_ms': yolo_time,
            'class_metrics': {k: {kk: float(vv) for kk, vv in v.items()} 
                            for k, v in yolo_class_metrics.items()},
            'confusion_matrix': yolo_cm.tolist()
        },
        'cnn': {
            'accuracy': cnn_accuracy,
            'inference_time_ms': cnn_time,
            'class_metrics': {k: {kk: float(vv) for kk, vv in v.items()} 
                            for k, v in cnn_class_metrics.items()},
            'confusion_matrix': cnn_cm.tolist()
        },
        'best_model': best_model
    }
    
    output_path = os.path.join(BASE_DIR, "runs", "model_comparison.json")
    with open(output_path, 'w') as f:
        json.dump(comparison_results, f, indent=2)
    
    print(f"\nComparison results saved to: {output_path}")


if __name__ == "__main__":
    main()
