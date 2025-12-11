"""
Evaluation Metrics for Anomaly Detection and Dataset Recovery
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_curve, auc, precision_recall_curve, 
                            average_precision_score, confusion_matrix,
                            accuracy_score, precision_score, recall_score, f1_score)
from typing import Dict, List, Tuple
from scipy.stats import wasserstein_distance


def compute_reconstruction_metrics(original: np.ndarray, 
                                   reconstructed: np.ndarray) -> Dict[str, float]:
    """
    Compute various reconstruction quality metrics
    
    Args:
        original: Original images
        reconstructed: Reconstructed images
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Mean Squared Error
    metrics['mse'] = np.mean((original - reconstructed) ** 2)
    
    # Root Mean Squared Error
    metrics['rmse'] = np.sqrt(metrics['mse'])
    
    # Mean Absolute Error
    metrics['mae'] = np.mean(np.abs(original - reconstructed))
    
    # Peak Signal-to-Noise Ratio
    max_pixel = 1.0  # Assuming normalized images
    metrics['psnr'] = 20 * np.log10(max_pixel / (np.sqrt(metrics['mse']) + 1e-8))
    
    # Structural Similarity Index (simplified version)
    # Full SSIM would require window-based computation
    mean_orig = np.mean(original)
    mean_recon = np.mean(reconstructed)
    std_orig = np.std(original)
    std_recon = np.std(reconstructed)
    covariance = np.mean((original - mean_orig) * (reconstructed - mean_recon))
    
    c1 = (0.01 * max_pixel) ** 2
    c2 = (0.03 * max_pixel) ** 2
    
    ssim_numerator = (2 * mean_orig * mean_recon + c1) * (2 * covariance + c2)
    ssim_denominator = (mean_orig**2 + mean_recon**2 + c1) * (std_orig**2 + std_recon**2 + c2)
    metrics['ssim_approx'] = ssim_numerator / (ssim_denominator + 1e-8)
    
    # Per-pixel correlation
    flat_orig = original.flatten()
    flat_recon = reconstructed.flatten()
    metrics['correlation'] = np.corrcoef(flat_orig, flat_recon)[0, 1]
    
    return metrics


def compute_anomaly_detection_metrics(y_true: np.ndarray, 
                                      y_pred: np.ndarray,
                                      y_scores: np.ndarray = None) -> Dict[str, float]:
    """
    Compute anomaly detection metrics
    
    Args:
        y_true: True labels (1 for normal, -1 for anomaly)
        y_pred: Predicted labels
        y_scores: Anomaly scores (optional, for ROC/PR curves)
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Convert to binary (0 for normal, 1 for anomaly)
    y_true_binary = (y_true == -1).astype(int)
    y_pred_binary = (y_pred == -1).astype(int)
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true_binary, y_pred_binary)
    metrics['precision'] = precision_score(y_true_binary, y_pred_binary, zero_division=0)
    metrics['recall'] = recall_score(y_true_binary, y_pred_binary, zero_division=0)
    metrics['f1_score'] = f1_score(y_true_binary, y_pred_binary, zero_division=0)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary).ravel()
    metrics['true_positives'] = tp
    metrics['true_negatives'] = tn
    metrics['false_positives'] = fp
    metrics['false_negatives'] = fn
    
    # Specificity
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # ROC-AUC and PR-AUC if scores provided
    if y_scores is not None:
        # For anomaly detection, higher scores should indicate anomalies
        # Invert if needed
        fpr, tpr, _ = roc_curve(y_true_binary, y_scores)
        metrics['roc_auc'] = auc(fpr, tpr)
        
        precision_curve, recall_curve, _ = precision_recall_curve(y_true_binary, y_scores)
        metrics['pr_auc'] = auc(recall_curve, precision_curve)
        metrics['average_precision'] = average_precision_score(y_true_binary, y_scores)
    
    return metrics


def plot_roc_curve(y_true: np.ndarray, y_scores: np.ndarray, 
                   title: str = "ROC Curve"):
    """
    Plot ROC curve
    
    Args:
        y_true: True labels (1 for normal, -1 for anomaly)
        y_scores: Anomaly scores
        title: Plot title
    """
    y_true_binary = (y_true == -1).astype(int)
    
    fpr, tpr, thresholds = roc_curve(y_true_binary, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_precision_recall_curve(y_true: np.ndarray, y_scores: np.ndarray,
                                title: str = "Precision-Recall Curve"):
    """
    Plot Precision-Recall curve
    
    Args:
        y_true: True labels
        y_scores: Anomaly scores
        title: Plot title
    """
    y_true_binary = (y_true == -1).astype(int)
    
    precision, recall, thresholds = precision_recall_curve(y_true_binary, y_scores)
    pr_auc = auc(recall, precision)
    avg_precision = average_precision_score(y_true_binary, y_scores)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2,
             label=f'PR curve (AUC = {pr_auc:.3f}, AP = {avg_precision:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_score_distribution(scores_normal: np.ndarray, 
                           scores_anomaly: np.ndarray,
                           title: str = "Anomaly Score Distribution"):
    """
    Plot distribution of anomaly scores for normal vs anomalous samples
    
    Args:
        scores_normal: Scores for normal samples
        scores_anomaly: Scores for anomalous samples
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    
    plt.hist(scores_normal, bins=50, alpha=0.6, label='Normal', color='green', density=True)
    plt.hist(scores_anomaly, bins=50, alpha=0.6, label='Anomaly', color='red', density=True)
    
    plt.xlabel('Anomaly Score')
    plt.ylabel('Density')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_reconstruction_comparison(original: np.ndarray,
                                  corrupted: np.ndarray,
                                  recovered: np.ndarray,
                                  num_samples: int = 5):
    """
    Plot side-by-side comparison of original, corrupted, and recovered images
    
    Args:
        original: Original images
        corrupted: Corrupted images
        recovered: Recovered images
        num_samples: Number of samples to display
    """
    num_samples = min(num_samples, len(original))
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(9, num_samples * 2.5))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_samples):
        # Original
        img_orig = original[idx]
        if len(img_orig.shape) == 3:
            img_orig = img_orig.squeeze()
        axes[idx, 0].imshow(img_orig, cmap='gray')
        axes[idx, 0].axis('off')
        if idx == 0:
            axes[idx, 0].set_title('Original', fontsize=12, fontweight='bold')
        
        # Corrupted
        img_corr = corrupted[idx]
        if len(img_corr.shape) == 3:
            img_corr = img_corr.squeeze()
        axes[idx, 1].imshow(img_corr, cmap='gray')
        axes[idx, 1].axis('off')
        if idx == 0:
            axes[idx, 1].set_title('Corrupted', fontsize=12, fontweight='bold')
        
        # Recovered
        img_rec = recovered[idx]
        if len(img_rec.shape) == 3:
            img_rec = img_rec.squeeze()
        axes[idx, 2].imshow(img_rec, cmap='gray')
        axes[idx, 2].axis('off')
        if idx == 0:
            axes[idx, 2].set_title('Recovered', fontsize=12, fontweight='bold')
        
        # Calculate metrics
        mse_corrupted = np.mean((original[idx] - corrupted[idx]) ** 2)
        mse_recovered = np.mean((original[idx] - recovered[idx]) ** 2)
        improvement = (mse_corrupted - mse_recovered) / mse_corrupted * 100
        
        axes[idx, 2].text(0.5, -0.15, 
                         f'MSE: {mse_recovered:.4f} ({improvement:+.1f}%)',
                         transform=axes[idx, 2].transAxes,
                         ha='center', fontsize=9)
    
    plt.suptitle('Image Recovery Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def compare_methods(results_dict: Dict[str, Dict[str, float]],
                   metric_name: str = 'mse') -> None:
    """
    Compare multiple methods using bar plot
    
    Args:
        results_dict: Dictionary of method names to their metrics
        metric_name: Name of metric to compare
    """
    methods = list(results_dict.keys())
    values = [results_dict[method][metric_name] for method in methods]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, values, color='skyblue', edgecolor='black', alpha=0.7)
    
    # Color the best method
    best_idx = np.argmin(values) if 'mse' in metric_name.lower() or 'error' in metric_name.lower() else np.argmax(values)
    bars[best_idx].set_color('green')
    bars[best_idx].set_alpha(0.9)
    
    plt.xlabel('Method', fontsize=12)
    plt.ylabel(metric_name.upper(), fontsize=12)
    plt.title(f'Comparison of Methods by {metric_name.upper()}', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()


def compute_distribution_distance(original: np.ndarray, 
                                 reconstructed: np.ndarray) -> Dict[str, float]:
    """
    Compute distribution-based metrics
    
    Args:
        original: Original images
        reconstructed: Reconstructed images
        
    Returns:
        Dictionary of distribution metrics
    """
    metrics = {}
    
    # Flatten images
    flat_orig = original.flatten()
    flat_recon = reconstructed.flatten()
    
    # Wasserstein distance (Earth Mover's Distance)
    metrics['wasserstein_distance'] = wasserstein_distance(flat_orig, flat_recon)
    
    # KL divergence (histogram-based approximation)
    hist_orig, bins = np.histogram(flat_orig, bins=50, density=True)
    hist_recon, _ = np.histogram(flat_recon, bins=bins, density=True)
    
    # Add small epsilon to avoid log(0)
    hist_orig = hist_orig + 1e-10
    hist_recon = hist_recon + 1e-10
    
    # Normalize
    hist_orig = hist_orig / np.sum(hist_orig)
    hist_recon = hist_recon / np.sum(hist_recon)
    
    metrics['kl_divergence'] = np.sum(hist_orig * np.log(hist_orig / hist_recon))
    
    # Jensen-Shannon divergence
    m = 0.5 * (hist_orig + hist_recon)
    metrics['js_divergence'] = 0.5 * np.sum(hist_orig * np.log(hist_orig / m)) + \
                               0.5 * np.sum(hist_recon * np.log(hist_recon / m))
    
    return metrics


def create_evaluation_report(original: np.ndarray,
                            corrupted: np.ndarray,
                            recovered_dict: Dict[str, np.ndarray],
                            method_names: List[str] = None) -> Dict:
    """
    Create comprehensive evaluation report
    
    Args:
        original: Original clean images
        corrupted: Corrupted images
        recovered_dict: Dictionary of recovered images from different methods
        method_names: Names of methods
        
    Returns:
        Dictionary containing all evaluation metrics
    """
    report = {}
    
    # Baseline: corrupted vs original
    print("=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)
    print("\nBaseline (Corrupted vs Original):")
    baseline_metrics = compute_reconstruction_metrics(original, corrupted)
    report['baseline'] = baseline_metrics
    for metric, value in baseline_metrics.items():
        print(f"  {metric}: {value:.6f}")
    
    # Evaluate each recovery method
    if method_names is None:
        method_names = list(recovered_dict.keys())
    
    for method_name in method_names:
        if method_name in recovered_dict:
            print(f"\n{method_name}:")
            recovered = recovered_dict[method_name]
            
            # Reconstruction metrics
            recon_metrics = compute_reconstruction_metrics(original, recovered)
            
            # Distribution metrics
            dist_metrics = compute_distribution_distance(original, recovered)
            
            # Combine metrics
            all_metrics = {**recon_metrics, **dist_metrics}
            report[method_name] = all_metrics
            
            # Print metrics
            for metric, value in all_metrics.items():
                print(f"  {metric}: {value:.6f}")
            
            # Improvement over baseline
            mse_improvement = (baseline_metrics['mse'] - recon_metrics['mse']) / baseline_metrics['mse'] * 100
            print(f"  MSE improvement: {mse_improvement:+.2f}%")
    
    print("\n" + "=" * 60)
    
    return report


def plot_training_history(history: Dict[str, List[float]], 
                         title: str = "Training History"):
    """
    Plot training history
    
    Args:
        history: Dictionary containing training metrics
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    
    for metric_name, values in history.items():
        plt.plot(values, label=metric_name, linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

