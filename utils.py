"""
Utility functions for Altered EMNIST Anomaly Detection Project
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List
import torch
from sklearn.metrics import confusion_matrix, classification_report


def load_altered_emnist(filepath: str) -> Dict[str, np.ndarray]:
    """
    Load the altered EMNIST dataset from .npz file
    
    Args:
        filepath: Path to the .npz file
        
    Returns:
        Dictionary containing the dataset arrays
    """
    data = np.load(filepath)
    print(f"Keys in dataset: {list(data.keys())}")
    
    dataset = {}
    for key in data.keys():
        dataset[key] = data[key]
        print(f"{key}: shape={data[key].shape}, dtype={data[key].dtype}")
    
    return dataset


def visualize_samples(images: np.ndarray, labels: np.ndarray = None, 
                     num_samples: int = 25, title: str = "Sample Images",
                     predictions: np.ndarray = None, figsize: Tuple[int, int] = (12, 12)):
    """
    Visualize a grid of images from the dataset
    
    Args:
        images: Array of images (N, H, W) or (N, C, H, W)
        labels: Optional labels for the images
        num_samples: Number of samples to display
        title: Title for the plot
        predictions: Optional predictions to display alongside labels
        figsize: Figure size
    """
    num_samples = min(num_samples, len(images))
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=figsize)
    axes = axes.flatten()
    
    for idx in range(num_samples):
        img = images[idx]
        
        # Handle different image formats
        if len(img.shape) == 3 and img.shape[0] in [1, 3]:  # (C, H, W)
            img = np.transpose(img, (1, 2, 0))
        if img.shape[-1] == 1:  # (H, W, 1)
            img = img.squeeze()
            
        axes[idx].imshow(img, cmap='gray')
        axes[idx].axis('off')
        
        # Add label information
        if labels is not None:
            if predictions is not None:
                color = 'green' if labels[idx] == predictions[idx] else 'red'
                axes[idx].set_title(f'True: {labels[idx]}\nPred: {predictions[idx]}', 
                                   fontsize=8, color=color)
            else:
                axes[idx].set_title(f'Label: {labels[idx]}', fontsize=8)
    
    # Hide unused subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def analyze_dataset_statistics(images: np.ndarray, labels: np.ndarray = None) -> Dict:
    """
    Compute and display statistics about the dataset
    
    Args:
        images: Array of images
        labels: Optional labels
        
    Returns:
        Dictionary of statistics
    """
    stats = {
        'num_samples': len(images),
        'image_shape': images[0].shape,
        'mean': np.mean(images),
        'std': np.std(images),
        'min': np.min(images),
        'max': np.max(images),
        'median': np.median(images)
    }
    
    print("Dataset Statistics:")
    print(f"  Number of samples: {stats['num_samples']}")
    print(f"  Image shape: {stats['image_shape']}")
    print(f"  Pixel value range: [{stats['min']:.4f}, {stats['max']:.4f}]")
    print(f"  Mean: {stats['mean']:.4f}")
    print(f"  Std: {stats['std']:.4f}")
    print(f"  Median: {stats['median']:.4f}")
    
    if labels is not None:
        unique_labels, counts = np.unique(labels, return_counts=True)
        stats['unique_labels'] = unique_labels
        stats['label_counts'] = counts
        print(f"\n  Number of unique labels: {len(unique_labels)}")
        print(f"  Label distribution: {dict(zip(unique_labels, counts))}")
    
    return stats


def plot_pixel_distribution(images: np.ndarray, title: str = "Pixel Value Distribution"):
    """
    Plot the distribution of pixel values
    
    Args:
        images: Array of images
        title: Title for the plot
    """
    plt.figure(figsize=(12, 4))
    
    # Overall distribution
    plt.subplot(1, 2, 1)
    plt.hist(images.flatten(), bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.title(f'{title} - Histogram')
    plt.grid(True, alpha=0.3)
    
    # Per-sample mean distribution
    plt.subplot(1, 2, 2)
    sample_means = images.reshape(len(images), -1).mean(axis=1)
    plt.hist(sample_means, bins=50, alpha=0.7, color='orange', edgecolor='black')
    plt.xlabel('Mean Pixel Value per Image')
    plt.ylabel('Frequency')
    plt.title('Distribution of Image Means')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def detect_corruption_patterns(images: np.ndarray, sample_size: int = 1000) -> Dict:
    """
    Analyze potential corruption patterns in the dataset
    
    Args:
        images: Array of images
        sample_size: Number of samples to analyze
        
    Returns:
        Dictionary of detected patterns
    """
    sample_size = min(sample_size, len(images))
    sample_images = images[:sample_size]
    
    patterns = {}
    
    # Check for unusual pixel values
    min_val, max_val = np.min(sample_images), np.max(sample_images)
    patterns['value_range'] = (min_val, max_val)
    patterns['has_negative'] = min_val < 0
    patterns['exceeds_one'] = max_val > 1.0
    
    # Check for dead pixels (always same value)
    flat_images = sample_images.reshape(sample_size, -1)
    pixel_std = np.std(flat_images, axis=0)
    patterns['dead_pixels_ratio'] = np.sum(pixel_std == 0) / len(pixel_std)
    
    # Check for noise patterns
    patterns['avg_std_per_image'] = np.mean([np.std(img) for img in sample_images])
    
    # Check for spatial patterns
    if len(sample_images.shape) >= 3:
        # Check if certain regions are consistently corrupted
        mean_image = np.mean(sample_images, axis=0)
        patterns['spatial_variance'] = np.std(mean_image)
    
    print("Detected Corruption Patterns:")
    for key, value in patterns.items():
        print(f"  {key}: {value}")
    
    return patterns


def compare_reconstructions(original: np.ndarray, reconstructed: np.ndarray, 
                           num_samples: int = 10, title: str = "Original vs Reconstructed"):
    """
    Visualize original and reconstructed images side by side
    
    Args:
        original: Original images
        reconstructed: Reconstructed images
        num_samples: Number of samples to display
        title: Title for the plot
    """
    num_samples = min(num_samples, len(original), len(reconstructed))
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(6, num_samples * 2))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_samples):
        # Original
        img_orig = original[idx]
        if len(img_orig.shape) == 3 and img_orig.shape[0] in [1, 3]:
            img_orig = np.transpose(img_orig, (1, 2, 0))
        if img_orig.shape[-1] == 1:
            img_orig = img_orig.squeeze()
        
        axes[idx, 0].imshow(img_orig, cmap='gray')
        axes[idx, 0].axis('off')
        if idx == 0:
            axes[idx, 0].set_title('Original', fontsize=12)
        
        # Reconstructed
        img_recon = reconstructed[idx]
        if len(img_recon.shape) == 3 and img_recon.shape[0] in [1, 3]:
            img_recon = np.transpose(img_recon, (1, 2, 0))
        if img_recon.shape[-1] == 1:
            img_recon = img_recon.squeeze()
        
        axes[idx, 1].imshow(img_recon, cmap='gray')
        axes[idx, 1].axis('off')
        if idx == 0:
            axes[idx, 1].set_title('Reconstructed', fontsize=12)
        
        # Calculate MSE for this pair
        mse = np.mean((original[idx] - reconstructed[idx]) ** 2)
        axes[idx, 1].text(0.5, -0.1, f'MSE: {mse:.4f}', 
                         transform=axes[idx, 1].transAxes,
                         ha='center', fontsize=8)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         labels: List = None, title: str = "Confusion Matrix"):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of label names
        title: Title for the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    plt.tight_layout()
    plt.show()
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=labels if labels else None))

