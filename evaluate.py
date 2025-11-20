"""
Comprehensive Performance Metrics Evaluation for Diabetic Retinopathy Detection
Implements all metrics mentioned in research objectives:
- Accuracy, Precision, Recall, F1-Score (macro and weighted)
- AUC-ROC curves (one-vs-rest for multi-class)
- Cohen's Kappa score (quadratic weighted)
- Confusion Matrix visualization
- Per-class Sensitivity and Specificity
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, cohen_kappa_score, roc_auc_score, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import json
from pathlib import Path
import pandas as pd
from model import load_model, test_transforms, classes as class_names, model as global_model, device


class ImageFolderDataset(Dataset):
    """Custom dataset for loading images from folders with labels"""
    
    def __init__(self, image_folder, labels_dict=None, transform=None):
        """
        Args:
            image_folder: Path to folder containing images
            labels_dict: Dictionary mapping image filename to class label (0-4)
                        If None, tries to load from labels.json in same folder
            transform: Torchvision transforms to apply
        """
        self.image_folder = Path(image_folder)
        self.transform = transform or test_transforms
        self.image_files = []
        self.labels = []
        
        # Load labels
        if labels_dict is None:
            labels_path = self.image_folder / "labels.json"
            if labels_path.exists():
                with open(labels_path, 'r') as f:
                    labels_dict = json.load(f)
            else:
                raise FileNotFoundError(
                    f"No labels.json found in {image_folder}. "
                    "Please provide labels_dict or create labels.json with format: "
                    '{"image1.jpg": 0, "image2.png": 2, ...}'
                )
        
        # Collect image files and their labels
        for img_file, label in labels_dict.items():
            img_path = self.image_folder / img_file
            if img_path.exists():
                self.image_files.append(img_path)
                self.labels.append(int(label))
        
        if len(self.image_files) == 0:
            raise ValueError(f"No valid images found in {image_folder}")
        
        print(f"✓ Loaded {len(self.image_files)} images for evaluation")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label = self.labels[idx]
        
        # Load and transform image
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        return image, label


def evaluate_model(model, test_loader, device='cpu'):
    """
    Run model inference on test set and collect predictions
    
    Args:
        model: Trained PyTorch model
        test_loader: DataLoader for test dataset
        device: 'cuda' or 'cpu'
    
    Returns:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities for each class
    """
    model.eval()
    model.to(device)
    
    y_true = []
    y_pred = []
    y_prob = []
    
    print("Running model inference...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            
            # Get probabilities
            probabilities = torch.exp(outputs)  # Convert log softmax to probabilities
            
            # Get predictions
            _, predicted = torch.max(outputs.data, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_prob.extend(probabilities.cpu().numpy())
    
    return np.array(y_true), np.array(y_pred), np.array(y_prob)


def calculate_metrics(y_true, y_pred, y_prob, class_names):
    """
    Calculate comprehensive performance metrics
    
    Returns:
        Dictionary containing all metrics
    """
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Cohen's Kappa (Quadratic Weighted)
    metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    
    # Per-class metrics
    per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    metrics['per_class'] = {}
    for i, class_name in enumerate(class_names):
        metrics['per_class'][class_name] = {
            'precision': per_class_precision[i],
            'recall': per_class_recall[i],
            'f1_score': per_class_f1[i]
        }
    
    # Confusion matrix
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    
    # Calculate sensitivity and specificity per class
    cm = metrics['confusion_matrix']
    metrics['sensitivity_specificity'] = {}
    for i, class_name in enumerate(class_names):
        # Sensitivity (Recall/TPR) for class i
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # Specificity (TNR) for class i
        tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - tp)
        fp = cm[:, i].sum() - tp
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics['sensitivity_specificity'][class_name] = {
            'sensitivity': sensitivity,
            'specificity': specificity
        }
    
    # AUC-ROC (one-vs-rest for multi-class)
    try:
        y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
        
        # Calculate AUC for each class
        metrics['auc_roc'] = {}
        for i, class_name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            metrics['auc_roc'][class_name] = {
                'auc': roc_auc,
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist()
            }
        
        # Macro average AUC
        metrics['auc_roc_macro'] = np.mean([v['auc'] for v in metrics['auc_roc'].values()])
    except Exception as e:
        print(f"Warning: Could not calculate AUC-ROC: {e}")
        metrics['auc_roc'] = None
        metrics['auc_roc_macro'] = None
    
    return metrics


def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix.png'):
    """
    Plot and save confusion matrix heatmap
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Diabetic Retinopathy Classification', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to: {save_path}")
    plt.close()


def plot_roc_curves(metrics, class_names, save_path='roc_curves.png'):
    """
    Plot ROC curves for all classes
    """
    if metrics['auc_roc'] is None:
        print("⚠ Skipping ROC curve plot (AUC data not available)")
        return
    
    plt.figure(figsize=(12, 8))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, class_name in enumerate(class_names):
        auc_data = metrics['auc_roc'][class_name]
        plt.plot(auc_data['fpr'], auc_data['tpr'], 
                color=colors[i], lw=2,
                label=f'{class_name} (AUC = {auc_data["auc"]:.3f})')
    
    # Plot diagonal line
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curves - Multi-class DR Classification\n(Macro-Average AUC = {metrics["auc_roc_macro"]:.3f})', 
              fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ ROC curves saved to: {save_path}")
    plt.close()


def plot_metrics_summary(metrics, class_names, save_path='metrics_summary.png'):
    """
    Create a comprehensive metrics summary visualization
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Per-class Precision, Recall, F1-Score
    ax1 = axes[0, 0]
    class_metrics = metrics['per_class']
    x = np.arange(len(class_names))
    width = 0.25
    
    precisions = [class_metrics[c]['precision'] for c in class_names]
    recalls = [class_metrics[c]['recall'] for c in class_names]
    f1s = [class_metrics[c]['f1_score'] for c in class_names]
    
    ax1.bar(x - width, precisions, width, label='Precision', color='skyblue')
    ax1.bar(x, recalls, width, label='Recall', color='lightcoral')
    ax1.bar(x + width, f1s, width, label='F1-Score', color='lightgreen')
    
    ax1.set_ylabel('Score', fontsize=11)
    ax1.set_title('Per-Class Performance Metrics', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(class_names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, 1.0])
    
    # 2. Sensitivity vs Specificity
    ax2 = axes[0, 1]
    sens_spec = metrics['sensitivity_specificity']
    sensitivities = [sens_spec[c]['sensitivity'] for c in class_names]
    specificities = [sens_spec[c]['specificity'] for c in class_names]
    
    x = np.arange(len(class_names))
    width = 0.35
    ax2.bar(x - width/2, sensitivities, width, label='Sensitivity (TPR)', color='mediumseagreen')
    ax2.bar(x + width/2, specificities, width, label='Specificity (TNR)', color='mediumpurple')
    
    ax2.set_ylabel('Score', fontsize=11)
    ax2.set_title('Sensitivity & Specificity per Class', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(class_names, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim([0, 1.0])
    
    # 3. Overall Metrics Comparison
    ax3 = axes[1, 0]
    overall_metrics = {
        'Accuracy': metrics['accuracy'],
        'Precision\n(Macro)': metrics['precision_macro'],
        'Precision\n(Weighted)': metrics['precision_weighted'],
        'Recall\n(Macro)': metrics['recall_macro'],
        'Recall\n(Weighted)': metrics['recall_weighted'],
        'F1-Score\n(Macro)': metrics['f1_macro'],
        'F1-Score\n(Weighted)': metrics['f1_weighted'],
        "Cohen's κ\n(Quadratic)": metrics['cohen_kappa']
    }
    
    metric_names = list(overall_metrics.keys())
    metric_values = list(overall_metrics.values())
    colors_bars = ['#1f77b4' if v >= 0.8 else '#ff7f0e' if v >= 0.6 else '#d62728' for v in metric_values]
    
    bars = ax3.barh(metric_names, metric_values, color=colors_bars, alpha=0.7)
    ax3.set_xlabel('Score', fontsize=11)
    ax3.set_title('Overall Performance Metrics', fontsize=12, fontweight='bold')
    ax3.set_xlim([0, 1.0])
    ax3.grid(axis='x', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, metric_values)):
        ax3.text(val + 0.02, i, f'{val:.3f}', va='center', fontsize=9)
    
    # 4. Per-class AUC-ROC
    ax4 = axes[1, 1]
    if metrics['auc_roc'] is not None:
        aucs = [metrics['auc_roc'][c]['auc'] for c in class_names]
        colors_auc = plt.cm.viridis(np.linspace(0.3, 0.9, len(class_names)))
        bars = ax4.bar(class_names, aucs, color=colors_auc, alpha=0.8)
        ax4.axhline(y=metrics['auc_roc_macro'], color='red', linestyle='--', 
                   linewidth=2, label=f'Macro Avg: {metrics["auc_roc_macro"]:.3f}')
        ax4.set_ylabel('AUC Score', fontsize=11)
        ax4.set_title('AUC-ROC per Class', fontsize=12, fontweight='bold')
        ax4.set_xticklabels(class_names, rotation=45, ha='right')
        ax4.legend()
        ax4.grid(axis='y', alpha=0.3)
        ax4.set_ylim([0, 1.0])
        
        # Add value labels
        for bar, val in zip(bars, aucs):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    else:
        ax4.text(0.5, 0.5, 'AUC-ROC data not available', 
                ha='center', va='center', fontsize=12, transform=ax4.transAxes)
        ax4.set_xticks([])
        ax4.set_yticks([])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Metrics summary saved to: {save_path}")
    plt.close()


def print_metrics_report(metrics, class_names):
    """
    Print comprehensive metrics report to console
    """
    print("\n" + "="*80)
    print(" COMPREHENSIVE PERFORMANCE EVALUATION REPORT ".center(80, "="))
    print("="*80 + "\n")
    
    # Overall metrics
    print("📊 OVERALL METRICS")
    print("-" * 80)
    print(f"  Accuracy:                    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision (Macro):           {metrics['precision_macro']:.4f}")
    print(f"  Precision (Weighted):        {metrics['precision_weighted']:.4f}")
    print(f"  Recall (Macro):              {metrics['recall_macro']:.4f}")
    print(f"  Recall (Weighted):           {metrics['recall_weighted']:.4f}")
    print(f"  F1-Score (Macro):            {metrics['f1_macro']:.4f}")
    print(f"  F1-Score (Weighted):         {metrics['f1_weighted']:.4f}")
    print(f"  Cohen's Kappa (Quadratic):   {metrics['cohen_kappa']:.4f}")
    if metrics['auc_roc_macro'] is not None:
        print(f"  AUC-ROC (Macro Average):     {metrics['auc_roc_macro']:.4f}")
    
    # Per-class metrics
    print("\n📈 PER-CLASS PERFORMANCE")
    print("-" * 80)
    print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'AUC-ROC':<10}")
    print("-" * 80)
    for class_name in class_names:
        p = metrics['per_class'][class_name]['precision']
        r = metrics['per_class'][class_name]['recall']
        f1 = metrics['per_class'][class_name]['f1_score']
        auc_val = metrics['auc_roc'][class_name]['auc'] if metrics['auc_roc'] else 0
        print(f"{class_name:<20} {p:<12.4f} {r:<12.4f} {f1:<12.4f} {auc_val:<10.4f}")
    
    # Sensitivity & Specificity
    print("\n🎯 SENSITIVITY & SPECIFICITY (Clinical Metrics)")
    print("-" * 80)
    print(f"{'Class':<20} {'Sensitivity (TPR)':<20} {'Specificity (TNR)':<20}")
    print("-" * 80)
    for class_name in class_names:
        sens = metrics['sensitivity_specificity'][class_name]['sensitivity']
        spec = metrics['sensitivity_specificity'][class_name]['specificity']
        print(f"{class_name:<20} {sens:<20.4f} {spec:<20.4f}")
    
    print("\n" + "="*80 + "\n")


def save_metrics_json(metrics, save_path='evaluation_metrics.json'):
    """
    Save metrics to JSON file for later analysis
    """
    # Convert numpy arrays to lists for JSON serialization
    metrics_json = {
        'accuracy': float(metrics['accuracy']),
        'precision_macro': float(metrics['precision_macro']),
        'precision_weighted': float(metrics['precision_weighted']),
        'recall_macro': float(metrics['recall_macro']),
        'recall_weighted': float(metrics['recall_weighted']),
        'f1_macro': float(metrics['f1_macro']),
        'f1_weighted': float(metrics['f1_weighted']),
        'cohen_kappa': float(metrics['cohen_kappa']),
        'auc_roc_macro': float(metrics['auc_roc_macro']) if metrics['auc_roc_macro'] else None,
        'per_class': {k: {kk: float(vv) for kk, vv in v.items()} for k, v in metrics['per_class'].items()},
        'sensitivity_specificity': {k: {kk: float(vv) for kk, vv in v.items()} 
                                    for k, v in metrics['sensitivity_specificity'].items()},
        'confusion_matrix': metrics['confusion_matrix'].tolist(),
        'auc_roc': {k: {'auc': float(v['auc'])} for k, v in metrics['auc_roc'].items()} 
                   if metrics['auc_roc'] else None
    }
    
    with open(save_path, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    
    print(f"✓ Metrics saved to JSON: {save_path}")


def main(test_folder, model_path=None, output_dir='evaluation_results'):
    """
    Main evaluation pipeline
    
    Args:
        test_folder: Path to test images folder (must contain labels.json)
        model_path: Path to model checkpoint (default: uses model.py's loaded model)
        output_dir: Directory to save evaluation results
    """
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    print("\n🔬 DIABETIC RETINOPATHY DETECTION - COMPREHENSIVE EVALUATION")
    print("="*80 + "\n")
    
    # Load model
    if model_path:
        print(f"Loading model from: {model_path}")
        model = load_model(model_path)
    else:
        print("Using pre-loaded model from model.py")
        model = global_model
    
    # Create dataset and dataloader
    print(f"\nLoading test dataset from: {test_folder}")
    test_dataset = ImageFolderDataset(test_folder)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # Run evaluation
    y_true, y_pred, y_prob = evaluate_model(model, test_loader, device=device)
    print(f"✓ Evaluated {len(y_true)} images\n")
    
    # Calculate metrics
    print("Calculating comprehensive metrics...")
    metrics = calculate_metrics(y_true, y_pred, y_prob, class_names)
    
    # Print report
    print_metrics_report(metrics, class_names)
    
    # Save results
    print(f"\n💾 Saving evaluation results to: {output_dir}/")
    save_metrics_json(metrics, os.path.join(output_dir, 'evaluation_metrics.json'))
    plot_confusion_matrix(metrics['confusion_matrix'], class_names, 
                         os.path.join(output_dir, 'confusion_matrix.png'))
    plot_roc_curves(metrics, class_names, 
                   os.path.join(output_dir, 'roc_curves.png'))
    plot_metrics_summary(metrics, class_names, 
                        os.path.join(output_dir, 'metrics_summary.png'))
    
    print("\n✅ Evaluation complete!\n")
    
    return metrics


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python evaluate.py <test_folder_path> [output_dir]")
        print("\nExample:")
        print("  python evaluate.py ./test_images ./results")
        print("\nNote: test_folder must contain a 'labels.json' file with format:")
        print('  {"image1.jpg": 0, "image2.png": 2, ...}')
        print("\nClass labels: 0=No DR, 1=Mild, 2=Moderate, 3=Severe, 4=Proliferative DR")
        sys.exit(1)
    
    test_folder = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else 'evaluation_results'
    
    main(test_folder, output_dir=output_dir)
