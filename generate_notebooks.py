#!/usr/bin/env python3
"""
Generate Jupyter notebooks from Python scripts
"""

import json
import re

def create_notebook_2():
    """Create 2_anomaly_detection.ipynb"""
    
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# Part 2: Unsupervised Anomaly Detection\n\nThis notebook implements and compares multiple anomaly detection techniques.\n\n## Objectives:\n1. Train convolutional autoencoder for reconstruction-based detection\n2. Apply Isolation Forest for density-based detection\n3. Use statistical methods for distribution-based detection\n4. Compare and combine results from all methods"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Setup and Imports"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["import numpy as np\nimport matplotlib.pyplot as plt\nimport torch\nfrom anomaly_detection import *\nfrom evaluation import *\nfrom utils import *\n\n%matplotlib inline"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Load Processed Data"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Load processed data from Part 1\ndata = np.load('processed_data.npz')\nimages = data['images']\nlabels = data['labels'] if len(data['labels']) > 0 else None\n\nprint(f\"Loaded {len(images)} images\")\n\n# Split into train/test\ntrain_size = int(0.8 * len(images))\ntrain_images = images[:train_size]\ntest_images = images[train_size:]\n\nprint(f\"Training set: {len(train_images)} images\")\nprint(f\"Test set: {len(test_images)} images\")\n\n# Device configuration\ndevice = 'cuda' if torch.cuda.is_available() else 'cpu'\nprint(f\"\\nUsing device: {device}\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Technique 1: Convolutional Autoencoder\n\n**Approach:**\n- Train a convolutional autoencoder to learn normal data representation\n- Use reconstruction error as anomaly score\n- High reconstruction error indicates anomalous samples"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Create and train model\nprint(\"Training Convolutional Autoencoder...\")\nconv_ae = ConvAutoencoder(input_channels=1, latent_dim=64)\nhistory_conv = train_autoencoder(\n    conv_ae, train_images, \n    epochs=30, \n    batch_size=128,\n    learning_rate=0.001,\n    device=device\n)\n\n# Plot training history\nplot_training_history(history_conv, title=\"Conv Autoencoder Training History\")"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Compute reconstruction errors\nprint(\"Computing reconstruction errors...\")\ntrain_errors_conv = compute_reconstruction_errors(conv_ae, train_images, device=device)\ntest_errors_conv = compute_reconstruction_errors(conv_ae, test_images, device=device)\n\nprint(f\"Train reconstruction error: {np.mean(train_errors_conv):.6f} ± {np.std(train_errors_conv):.6f}\")\nprint(f\"Test reconstruction error: {np.mean(test_errors_conv):.6f} ± {np.std(test_errors_conv):.6f}\")"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize reconstruction errors\nplt.figure(figsize=(12, 5))\nplt.subplot(1, 2, 1)\nplt.hist(train_errors_conv, bins=50, alpha=0.7, label='Train', color='blue')\nplt.hist(test_errors_conv, bins=50, alpha=0.7, label='Test', color='orange')\nplt.xlabel('Reconstruction Error (MSE)')\nplt.ylabel('Frequency')\nplt.title('Distribution of Reconstruction Errors')\nplt.legend()\nplt.grid(True, alpha=0.3)\n\nplt.subplot(1, 2, 2)\nplt.scatter(range(len(test_errors_conv)), test_errors_conv, alpha=0.5, s=10)\nplt.xlabel('Sample Index')\nplt.ylabel('Reconstruction Error')\nplt.title('Reconstruction Errors per Sample')\nplt.grid(True, alpha=0.3)\nplt.tight_layout()\nplt.show()"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Identify anomalies (top 10% highest errors)\nthreshold_conv = np.percentile(train_errors_conv, 90)\nanomalies_conv = test_errors_conv > threshold_conv\nprint(f\"Anomalies detected: {np.sum(anomalies_conv)} / {len(test_images)} ({100*np.mean(anomalies_conv):.2f}%)\")"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize normal vs anomalous samples\nnormal_indices = np.where(~anomalies_conv)[0][:8]\nanomaly_indices = np.where(anomalies_conv)[0][:8]\n\nprint(\"Normal samples (low reconstruction error):\")\nvisualize_samples(test_images[normal_indices], num_samples=8, title=\"Normal Samples - Conv AE\")\n\nprint(\"\\nAnomalous samples (high reconstruction error):\")\nvisualize_samples(test_images[anomaly_indices], num_samples=8, title=\"Anomalous Samples - Conv AE\")"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize reconstructions\nprint(\"Reconstruction comparison:\")\nreconstructed_conv = reconstruct_images(conv_ae, test_images[:10], device=device)\ncompare_reconstructions(test_images[:10], reconstructed_conv, num_samples=10, title=\"Conv AE: Original vs Reconstructed\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Technique 2: Isolation Forest\n\n**Approach:**\n- Use Isolation Forest for outlier detection in feature space\n- Apply PCA for dimensionality reduction\n- Isolate anomalies based on path length in random trees"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Train Isolation Forest\nprint(\"Training Isolation Forest...\")\niso_forest = IsolationForestDetector(contamination=0.1, n_estimators=100)\niso_forest.fit(train_images, use_pca=True, n_components=50)"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Predict anomalies\nprint(\"Detecting anomalies...\")\npredictions_iso = iso_forest.predict(test_images)\nscores_iso = iso_forest.score_samples(test_images)\n\nanomalies_iso = predictions_iso == -1\nprint(f\"Anomalies detected: {np.sum(anomalies_iso)} / {len(test_images)} ({100*np.mean(anomalies_iso):.2f}%)\")"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize score distribution\nplt.figure(figsize=(10, 5))\nplt.hist(scores_iso[~anomalies_iso], bins=50, alpha=0.6, label='Normal', color='green')\nplt.hist(scores_iso[anomalies_iso], bins=50, alpha=0.6, label='Anomaly', color='red')\nplt.xlabel('Anomaly Score')\nplt.ylabel('Frequency')\nplt.title('Isolation Forest: Score Distribution')\nplt.legend()\nplt.grid(True, alpha=0.3)\nplt.tight_layout()\nplt.show()"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize detected anomalies\nnormal_indices_iso = np.where(~anomalies_iso)[0][:8]\nanomaly_indices_iso = np.where(anomalies_iso)[0][:8]\n\nprint(\"Normal samples (Isolation Forest):\")\nvisualize_samples(test_images[normal_indices_iso], num_samples=8, title=\"Normal Samples - Isolation Forest\")\n\nprint(\"\\nAnomalous samples (Isolation Forest):\")\nvisualize_samples(test_images[anomaly_indices_iso], num_samples=8, title=\"Anomalous Samples - Isolation Forest\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Technique 3: Statistical Anomaly Detection\n\n**Approach:**\n- Use statistical measures (mean, std) of pixel distributions\n- Detect samples that deviate significantly from reference statistics\n- Simple but effective for certain types of corruption"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Train statistical detector\nprint(\"Fitting statistical thresholds...\")\nstat_detector = StatisticalAnomalyDetector()\nstat_detector.fit(train_images, percentile=95)"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Detect anomalies\nprint(\"Detecting anomalies...\")\nscores_stat = stat_detector.score_samples(test_images)\npredictions_stat = stat_detector.predict(test_images, threshold=1.0)\n\nanomalies_stat = predictions_stat == -1\nprint(f\"Anomalies detected: {np.sum(anomalies_stat)} / {len(test_images)} ({100*np.mean(anomalies_stat):.2f}%)\")"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize\nplt.figure(figsize=(10, 5))\nplt.hist(scores_stat[~anomalies_stat], bins=50, alpha=0.6, label='Normal', color='green')\nplt.hist(scores_stat[anomalies_stat], bins=50, alpha=0.6, label='Anomaly', color='red')\nplt.xlabel('Anomaly Score')\nplt.ylabel('Frequency')\nplt.title('Statistical Detector: Score Distribution')\nplt.legend()\nplt.grid(True, alpha=0.3)\nplt.tight_layout()\nplt.show()"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Comparison of Techniques\n\nCompare detection results from all three methods and identify consensus anomalies."]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Compare detection overlap\noverlap_ae_iso = np.sum(anomalies_conv & anomalies_iso)\noverlap_ae_stat = np.sum(anomalies_conv & anomalies_stat)\noverlap_iso_stat = np.sum(anomalies_iso & anomalies_stat)\noverlap_all = np.sum(anomalies_conv & anomalies_iso & anomalies_stat)\n\nprint(\"Detection Overlap:\")\nprint(f\"  Conv AE & Isolation Forest: {overlap_ae_iso} samples\")\nprint(f\"  Conv AE & Statistical: {overlap_ae_stat} samples\")\nprint(f\"  Isolation Forest & Statistical: {overlap_iso_stat} samples\")\nprint(f\"  All three methods: {overlap_all} samples\")"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize samples detected by all methods\nif overlap_all > 0:\n    all_anomalies = np.where(anomalies_conv & anomalies_iso & anomalies_stat)[0][:8]\n    print(\"Samples detected as anomalous by ALL methods:\")\n    visualize_samples(test_images[all_anomalies], num_samples=min(8, len(all_anomalies)),\n                     title=\"Consensus Anomalies (All Methods)\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Save Results\n\nSave anomaly detection results for use in Part 3 (Dataset Recovery)."]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Save results\nprint(\"Saving anomaly detection results...\")\nnp.savez('anomaly_detection_results.npz',\n         test_images=test_images,\n         train_errors_conv=train_errors_conv,\n         test_errors_conv=test_errors_conv,\n         anomalies_conv=anomalies_conv,\n         scores_iso=scores_iso,\n         anomalies_iso=anomalies_iso,\n         scores_stat=scores_stat,\n         anomalies_stat=anomalies_stat)\n\n# Save model\ntorch.save(conv_ae.state_dict(), 'conv_autoencoder.pth')\nprint(\"Model saved to 'conv_autoencoder.pth'\")\nprint(\"\\nAnomaly detection complete!\")"]
        }
    ]
    
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open('2_anomaly_detection.ipynb', 'w') as f:
        json.dump(notebook, f, indent=2)
    print("✓ Created 2_anomaly_detection.ipynb")


def create_notebook_3():
    """Create 3_dataset_recovery.ipynb"""
    
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# Part 3: Dataset Recovery\n\nThis notebook implements various techniques to \"rebuild\" the corrupted dataset.\n\n## Objectives:\n1. Apply classical denoising filters\n2. Use autoencoder for reconstruction\n3. Apply PCA reconstruction\n4. Implement hybrid recovery pipeline\n5. Remove outliers\n6. Evaluate and compare all methods"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Setup and Imports"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["import numpy as np\nimport matplotlib.pyplot as plt\nimport torch\nfrom dataset_recovery import *\nfrom anomaly_detection import *\nfrom evaluation import *\nfrom utils import *\n\n%matplotlib inline"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Load Data and Model"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Load data\ndata = np.load('processed_data.npz')\nimages = data['images']\n\nanomaly_data = np.load('anomaly_detection_results.npz')\ntest_images = anomaly_data['test_images']\n\nprint(f\"Loaded {len(images)} total images\")\nprint(f\"Test set: {len(test_images)} images\")\n\n# Load trained autoencoder\ndevice = 'cuda' if torch.cuda.is_available() else 'cpu'\nprint(f\"Using device: {device}\")\n\nconv_ae = ConvAutoencoder(input_channels=1, latent_dim=64)\nconv_ae.load_state_dict(torch.load('conv_autoencoder.pth', map_location=device))\nconv_ae = conv_ae.to(device)\nprint(\"Loaded trained autoencoder\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Recovery Method 1: Denoising Filters\n\n**Approach:**\n- Apply various denoising filters to remove noise\n- Compare median, Gaussian, bilateral, and non-local means filters\n- Each filter has different strengths for different noise types"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["denoiser = ImageDenoiser()\n\n# Test different denoising methods\nprint(\"1. Median Filter (good for salt-and-pepper noise)...\")\ndenoised_median = denoiser.median_filter_denoise(test_images[:100], kernel_size=3)\n\nprint(\"2. Gaussian Filter (good for Gaussian noise)...\")\ndenoised_gaussian = denoiser.gaussian_filter_denoise(test_images[:100], sigma=1.0)\n\nprint(\"3. Bilateral Filter (edge-preserving)...\")\ndenoised_bilateral = denoiser.bilateral_filter_denoise(test_images[:100])\n\nprint(\"4. Non-Local Means (advanced denoising)...\")\ndenoised_nlm = denoiser.non_local_means_denoise(test_images[:100], h=10)"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize comparison\nsample_idx = 5\nfig, axes = plt.subplots(2, 3, figsize=(15, 10))\n\naxes[0, 0].imshow(test_images[sample_idx], cmap='gray')\naxes[0, 0].set_title('Original Corrupted', fontweight='bold')\naxes[0, 0].axis('off')\n\naxes[0, 1].imshow(denoised_median[sample_idx], cmap='gray')\naxes[0, 1].set_title('Median Filter', fontweight='bold')\naxes[0, 1].axis('off')\n\naxes[0, 2].imshow(denoised_gaussian[sample_idx], cmap='gray')\naxes[0, 2].set_title('Gaussian Filter', fontweight='bold')\naxes[0, 2].axis('off')\n\naxes[1, 0].imshow(denoised_bilateral[sample_idx], cmap='gray')\naxes[1, 0].set_title('Bilateral Filter', fontweight='bold')\naxes[1, 0].axis('off')\n\naxes[1, 1].imshow(denoised_nlm[sample_idx], cmap='gray')\naxes[1, 1].set_title('Non-Local Means', fontweight='bold')\naxes[1, 1].axis('off')\n\naxes[1, 2].axis('off')\n\nplt.suptitle('Comparison of Denoising Methods', fontsize=16, fontweight='bold')\nplt.tight_layout()\nplt.show()"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Recovery Method 2: Autoencoder Reconstruction\n\n**Approach:**\n- Use trained autoencoder to reconstruct images\n- Autoencoder learns to map corrupted data back to clean manifold\n- Effective for removing learned corruption patterns"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["print(\"Reconstructing images with autoencoder...\")\nreconstructed_ae = reconstruct_images(conv_ae, test_images[:100], device=device)\nif len(reconstructed_ae.shape) == 4:\n    reconstructed_ae = reconstructed_ae.squeeze(1)\n\n# Visualize reconstructions\ncompare_reconstructions(test_images[:10], reconstructed_ae[:10],\n                       num_samples=10, title=\"Autoencoder Reconstruction\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Recovery Method 3: PCA Reconstruction\n\n**Approach:**\n- Use PCA to project images to principal components\n- Reconstruct using only top components (removes noise in low-variance directions)\n- Linear method, fast and interpretable"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["print(\"Fitting PCA on training data...\")\ntrain_size = int(0.8 * len(images))\ntrain_images = images[:train_size]\n\npca_reconstructor = PCAReconstructor(n_components=100)\npca_reconstructor.fit(train_images)\n\nprint(\"Reconstructing test images...\")\nreconstructed_pca = pca_reconstructor.reconstruct(test_images[:100])\n\n# Visualize PCA reconstruction\ncompare_reconstructions(test_images[:10], reconstructed_pca[:10],\n                       num_samples=10, title=\"PCA Reconstruction\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Recovery Method 4: Hybrid Pipeline\n\n**Approach:**\n- Combine multiple recovery techniques in a pipeline\n- Step 1: Pixel value correction\n- Step 2: Denoising (bilateral filter)\n- Step 3: PCA reconstruction\n- Step 4: Autoencoder reconstruction\n- Step 5: Final normalization"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Create hybrid pipeline\npipeline = HybridRecoveryPipeline(autoencoder=conv_ae, device=device)\npipeline.fit_pca(train_images, n_components=100)\n\n# Apply pipeline\nprint(\"Applying hybrid recovery pipeline...\")\nrecovery_results = pipeline.recover(\n    test_images[:100],\n    use_denoising=True,\n    use_autoencoder=True,\n    use_pca=True,\n    denoise_method='bilateral'\n)"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize pipeline stages\nsample_idx = 7\nstages = ['original', 'value_corrected', 'denoised', 'pca_reconstructed', \n          'autoencoder_reconstructed', 'final']\nstage_names = ['Original', 'Value Corrected', 'Denoised', 'PCA Recon', 'AE Recon', 'Final']\n\nfig, axes = plt.subplots(2, 3, figsize=(15, 10))\naxes = axes.flatten()\n\nfor idx, (stage, name) in enumerate(zip(stages, stage_names)):\n    if stage in recovery_results:\n        img = recovery_results[stage][sample_idx]\n        if len(img.shape) == 3:\n            img = img.squeeze()\n        axes[idx].imshow(img, cmap='gray')\n        axes[idx].set_title(name, fontweight='bold')\n        axes[idx].axis('off')\n\nplt.suptitle('Hybrid Recovery Pipeline - Progressive Stages', fontsize=16, fontweight='bold')\nplt.tight_layout()\nplt.show()"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Recovery Method 5: Outlier Removal\n\n**Approach:**\n- Identify and remove severely corrupted samples\n- Use reconstruction error as quality metric\n- Keep only samples with acceptable reconstruction quality"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["outlier_remover = OutlierRemover()\n\n# Compute reconstruction errors\ntest_errors = anomaly_data['test_errors_conv']\n\n# Remove outliers\nprint(\"Removing outliers based on reconstruction error...\")\ncleaned_images, kept_indices = outlier_remover.remove_by_reconstruction_error(\n    test_images[:100], test_errors[:100], percentile=90\n)\n\nprint(f\"\\nOriginal dataset size: {len(test_images[:100])}\")\nprint(f\"Cleaned dataset size: {len(cleaned_images)}\")\nprint(f\"Removed: {len(test_images[:100]) - len(cleaned_images)} samples\")"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Visualize removed samples\nremoved_indices = np.array([i for i in range(100) if i not in kept_indices])\nif len(removed_indices) > 0:\n    print(\"Removed samples (high corruption):\")\n    visualize_samples(test_images[removed_indices[:8]], num_samples=min(8, len(removed_indices)),\n                     title=\"Removed Outliers\")\n\nprint(\"\\nRetained samples (acceptable quality):\")\nvisualize_samples(cleaned_images[:8], num_samples=8, title=\"Retained Samples\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Comparison of Recovery Methods\n\nEvaluate and compare all recovery methods."]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Check if we have original clean images for comparison\nif 'original_images' in data.files:\n    original_test = data['original_images'][train_size:train_size+100]\n    \n    print(\"Comparing recovery methods against original clean images...\")\n    \n    # Compute metrics for each method\n    methods = {\n        'Corrupted (Baseline)': test_images[:100],\n        'Median Filter': denoised_median,\n        'Bilateral Filter': denoised_bilateral,\n        'PCA Reconstruction': reconstructed_pca,\n        'Autoencoder': reconstructed_ae,\n        'Hybrid Pipeline': recovery_results['final']\n    }\n    \n    results = {}\n    for method_name, recovered in methods.items():\n        metrics = compute_reconstruction_metrics(original_test, recovered)\n        results[method_name] = metrics\n        print(f\"\\n{method_name}:\")\n        print(f\"  MSE: {metrics['mse']:.6f}\")\n        print(f\"  PSNR: {metrics['psnr']:.2f} dB\")\n        print(f\"  Correlation: {metrics['correlation']:.4f}\")\n    \n    # Plot comparison\n    compare_methods(results, metric_name='mse')\n    compare_methods(results, metric_name='psnr')\n    \n    # Create comprehensive report\n    report = create_evaluation_report(\n        original_test, test_images[:100], methods,\n        method_names=list(methods.keys())\n    )\nelse:\n    print(\"Original clean images not available for comparison.\")\n    print(\"Showing recovered images only...\")"]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Save Recovery Results"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Save recovery results\nprint(\"Saving recovery results...\")\nnp.savez('recovery_results.npz',\n         test_images=test_images[:100],\n         denoised_bilateral=denoised_bilateral,\n         reconstructed_pca=reconstructed_pca,\n         reconstructed_ae=reconstructed_ae,\n         hybrid_final=recovery_results['final'],\n         cleaned_images=cleaned_images,\n         kept_indices=kept_indices)\n\nprint(\"\\nDataset recovery complete!\")"]
        }
    ]
    
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open('3_dataset_recovery.ipynb', 'w') as f:
        json.dump(notebook, f, indent=2)
    print("✓ Created 3_dataset_recovery.ipynb")


if __name__ == "__main__":
    print("Generating Jupyter notebooks...")
    print()
    create_notebook_2()
    create_notebook_3()
    print()
    print("✓ All notebooks created successfully!")
    print()
    print("Created files:")
    print("  - 1_data_exploration.ipynb")
    print("  - 2_anomaly_detection.ipynb")
    print("  - 3_dataset_recovery.ipynb")

