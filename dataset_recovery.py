"""
Dataset Recovery Methods for Altered EMNIST
Implements various techniques to "rebuild" corrupted datasets
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import median_filter, gaussian_filter
from sklearn.decomposition import PCA
from typing import Tuple, Dict
import cv2


class ImageDenoiser:
    """
    Collection of denoising methods for image recovery
    """
    
    @staticmethod
    def median_filter_denoise(images: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """
        Apply median filter to remove salt-and-pepper noise
        
        Args:
            images: Input images
            kernel_size: Size of median filter kernel
            
        Returns:
            Denoised images
        """
        denoised = np.zeros_like(images)
        for i in range(len(images)):
            denoised[i] = median_filter(images[i], size=kernel_size)
        return denoised
    
    @staticmethod
    def gaussian_filter_denoise(images: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """
        Apply Gaussian filter to smooth noise
        
        Args:
            images: Input images
            sigma: Standard deviation for Gaussian kernel
            
        Returns:
            Denoised images
        """
        denoised = np.zeros_like(images)
        for i in range(len(images)):
            denoised[i] = gaussian_filter(images[i], sigma=sigma)
        return denoised
    
    @staticmethod
    def bilateral_filter_denoise(images: np.ndarray, d: int = 5, 
                                 sigma_color: float = 50, 
                                 sigma_space: float = 50) -> np.ndarray:
        """
        Apply bilateral filter (edge-preserving smoothing)
        
        Args:
            images: Input images
            d: Diameter of pixel neighborhood
            sigma_color: Filter sigma in color space
            sigma_space: Filter sigma in coordinate space
            
        Returns:
            Denoised images
        """
        denoised = np.zeros_like(images)
        for i in range(len(images)):
            # Convert to uint8 for cv2
            img = (images[i] * 255).astype(np.uint8)
            filtered = cv2.bilateralFilter(img, d, sigma_color, sigma_space)
            denoised[i] = filtered.astype(np.float32) / 255.0
        return denoised
    
    @staticmethod
    def non_local_means_denoise(images: np.ndarray, h: float = 10) -> np.ndarray:
        """
        Apply non-local means denoising
        
        Args:
            images: Input images
            h: Filter strength
            
        Returns:
            Denoised images
        """
        denoised = np.zeros_like(images)
        for i in range(len(images)):
            img = (images[i] * 255).astype(np.uint8)
            filtered = cv2.fastNlMeansDenoising(img, None, h, 7, 21)
            denoised[i] = filtered.astype(np.float32) / 255.0
        return denoised


class PixelValueCorrector:
    """
    Methods to correct pixel value corruptions
    """
    
    @staticmethod
    def clip_normalize(images: np.ndarray, min_val: float = 0.0, 
                      max_val: float = 1.0) -> np.ndarray:
        """
        Clip and normalize pixel values to valid range
        
        Args:
            images: Input images
            min_val: Minimum valid value
            max_val: Maximum valid value
            
        Returns:
            Corrected images
        """
        corrected = np.clip(images, min_val, max_val)
        return corrected
    
    @staticmethod
    def standardize_and_scale(images: np.ndarray) -> np.ndarray:
        """
        Standardize (z-score) and scale back to [0, 1]
        
        Args:
            images: Input images
            
        Returns:
            Corrected images
        """
        # Standardize
        mean = np.mean(images)
        std = np.std(images)
        standardized = (images - mean) / (std + 1e-8)
        
        # Scale to [0, 1]
        min_val = np.min(standardized)
        max_val = np.max(standardized)
        scaled = (standardized - min_val) / (max_val - min_val + 1e-8)
        
        return scaled
    
    @staticmethod
    def histogram_equalization(images: np.ndarray) -> np.ndarray:
        """
        Apply histogram equalization to improve contrast
        
        Args:
            images: Input images
            
        Returns:
            Corrected images
        """
        corrected = np.zeros_like(images)
        for i in range(len(images)):
            img = (images[i] * 255).astype(np.uint8)
            equalized = cv2.equalizeHist(img)
            corrected[i] = equalized.astype(np.float32) / 255.0
        return corrected
    
    @staticmethod
    def adaptive_histogram_equalization(images: np.ndarray, 
                                       clip_limit: float = 2.0,
                                       tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            images: Input images
            clip_limit: Threshold for contrast limiting
            tile_grid_size: Size of grid for histogram equalization
            
        Returns:
            Corrected images
        """
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        corrected = np.zeros_like(images)
        
        for i in range(len(images)):
            img = (images[i] * 255).astype(np.uint8)
            equalized = clahe.apply(img)
            corrected[i] = equalized.astype(np.float32) / 255.0
        
        return corrected


class OutlierRemover:
    """
    Methods to detect and remove outlier samples
    """
    
    @staticmethod
    def remove_by_reconstruction_error(images: np.ndarray, 
                                      reconstruction_errors: np.ndarray,
                                      percentile: float = 90) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove samples with high reconstruction error
        
        Args:
            images: Input images
            reconstruction_errors: Reconstruction error for each image
            percentile: Percentile threshold
            
        Returns:
            Cleaned images and indices of kept samples
        """
        threshold = np.percentile(reconstruction_errors, percentile)
        mask = reconstruction_errors <= threshold
        
        cleaned_images = images[mask]
        kept_indices = np.where(mask)[0]
        
        print(f"Removed {np.sum(~mask)} outliers ({100*(1-np.mean(mask)):.2f}%)")
        print(f"Kept {len(cleaned_images)} samples")
        
        return cleaned_images, kept_indices
    
    @staticmethod
    def remove_by_statistical_outliers(images: np.ndarray, 
                                      n_std: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove statistical outliers based on pixel statistics
        
        Args:
            images: Input images
            n_std: Number of standard deviations for threshold
            
        Returns:
            Cleaned images and indices of kept samples
        """
        flat_images = images.reshape(len(images), -1)
        
        # Compute per-image mean
        means = np.mean(flat_images, axis=1)
        
        # Compute overall statistics
        overall_mean = np.mean(means)
        overall_std = np.std(means)
        
        # Identify outliers
        z_scores = np.abs((means - overall_mean) / (overall_std + 1e-8))
        mask = z_scores <= n_std
        
        cleaned_images = images[mask]
        kept_indices = np.where(mask)[0]
        
        print(f"Removed {np.sum(~mask)} statistical outliers ({100*(1-np.mean(mask)):.2f}%)")
        print(f"Kept {len(cleaned_images)} samples")
        
        return cleaned_images, kept_indices


class PCAReconstructor:
    """
    Use PCA to reconstruct images by projecting to principal components
    Helps remove noise in directions with low variance
    """
    
    def __init__(self, n_components: int = 100):
        """
        Args:
            n_components: Number of principal components to keep
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components, random_state=42)
        self.scaler_mean = None
        self.scaler_std = None
    
    def fit(self, images: np.ndarray):
        """
        Fit PCA on training images
        
        Args:
            images: Training images
        """
        flat_images = images.reshape(len(images), -1)
        
        # Standardize
        self.scaler_mean = np.mean(flat_images, axis=0)
        self.scaler_std = np.std(flat_images, axis=0) + 1e-8
        standardized = (flat_images - self.scaler_mean) / self.scaler_std
        
        # Fit PCA
        self.pca.fit(standardized)
        
        explained_var = np.sum(self.pca.explained_variance_ratio_)
        print(f"PCA fitted with {self.n_components} components")
        print(f"Explained variance: {explained_var:.4f}")
    
    def reconstruct(self, images: np.ndarray) -> np.ndarray:
        """
        Reconstruct images using PCA
        
        Args:
            images: Input images
            
        Returns:
            Reconstructed images
        """
        original_shape = images.shape
        flat_images = images.reshape(len(images), -1)
        
        # Standardize
        standardized = (flat_images - self.scaler_mean) / self.scaler_std
        
        # Project and reconstruct
        transformed = self.pca.transform(standardized)
        reconstructed = self.pca.inverse_transform(transformed)
        
        # Inverse standardization
        reconstructed = reconstructed * self.scaler_std + self.scaler_mean
        
        # Reshape and clip
        reconstructed = reconstructed.reshape(original_shape)
        reconstructed = np.clip(reconstructed, 0, 1)
        
        return reconstructed


class HybridRecoveryPipeline:
    """
    Combines multiple recovery techniques in a pipeline
    """
    
    def __init__(self, autoencoder: nn.Module = None, device: str = 'cpu'):
        """
        Args:
            autoencoder: Trained autoencoder for reconstruction
            device: Device to use for autoencoder
        """
        self.autoencoder = autoencoder
        self.device = device
        self.denoiser = ImageDenoiser()
        self.corrector = PixelValueCorrector()
        self.pca_reconstructor = None
    
    def recover(self, images: np.ndarray, 
                use_denoising: bool = True,
                use_autoencoder: bool = True,
                use_pca: bool = False,
                denoise_method: str = 'bilateral') -> Dict[str, np.ndarray]:
        """
        Apply recovery pipeline
        
        Args:
            images: Corrupted images
            use_denoising: Whether to apply denoising
            use_autoencoder: Whether to use autoencoder reconstruction
            use_pca: Whether to use PCA reconstruction
            denoise_method: Denoising method ('median', 'gaussian', 'bilateral', 'nlm')
            
        Returns:
            Dictionary of recovered images at each stage
        """
        results = {'original': images.copy()}
        current = images.copy()
        
        # Step 1: Pixel value correction
        print("Step 1: Correcting pixel values...")
        current = self.corrector.clip_normalize(current, 0.0, 1.0)
        results['value_corrected'] = current.copy()
        
        # Step 2: Denoising
        if use_denoising:
            print(f"Step 2: Applying {denoise_method} denoising...")
            if denoise_method == 'median':
                current = self.denoiser.median_filter_denoise(current, kernel_size=3)
            elif denoise_method == 'gaussian':
                current = self.denoiser.gaussian_filter_denoise(current, sigma=1.0)
            elif denoise_method == 'bilateral':
                current = self.denoiser.bilateral_filter_denoise(current)
            elif denoise_method == 'nlm':
                current = self.denoiser.non_local_means_denoise(current, h=10)
            results['denoised'] = current.copy()
        
        # Step 3: PCA reconstruction
        if use_pca and self.pca_reconstructor is not None:
            print("Step 3: Applying PCA reconstruction...")
            current = self.pca_reconstructor.reconstruct(current)
            results['pca_reconstructed'] = current.copy()
        
        # Step 4: Autoencoder reconstruction
        if use_autoencoder and self.autoencoder is not None:
            print("Step 4: Applying autoencoder reconstruction...")
            self.autoencoder.eval()
            
            if len(current.shape) == 3:
                current_tensor = torch.FloatTensor(current[:, np.newaxis, :, :]).to(self.device)
            else:
                current_tensor = torch.FloatTensor(current).to(self.device)
            
            with torch.no_grad():
                if hasattr(self.autoencoder, 'encode'):
                    # VAE
                    if isinstance(self.autoencoder, type) and 'VAE' in str(type(self.autoencoder)):
                        reconstructed, _, _ = self.autoencoder(current_tensor)
                    else:
                        reconstructed = self.autoencoder(current_tensor)
                else:
                    reconstructed = self.autoencoder(current_tensor)
            
            current = reconstructed.cpu().numpy()
            if len(images.shape) == 3:
                current = current.squeeze(1)
            results['autoencoder_reconstructed'] = current.copy()
        
        # Step 5: Final normalization
        print("Step 5: Final normalization...")
        current = self.corrector.clip_normalize(current, 0.0, 1.0)
        results['final'] = current
        
        return results
    
    def fit_pca(self, images: np.ndarray, n_components: int = 100):
        """
        Fit PCA reconstructor
        
        Args:
            images: Training images
            n_components: Number of PCA components
        """
        self.pca_reconstructor = PCAReconstructor(n_components=n_components)
        self.pca_reconstructor.fit(images)


def compare_recovery_methods(original: np.ndarray, 
                            corrupted: np.ndarray,
                            recovered_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Compare different recovery methods using MSE
    
    Args:
        original: Original clean images (if available)
        corrupted: Corrupted images
        recovered_dict: Dictionary of recovered images
        
    Returns:
        Dictionary of MSE scores
    """
    results = {}
    
    # MSE with corrupted
    results['corrupted_mse'] = np.mean((original - corrupted) ** 2)
    
    # MSE for each recovery method
    for method_name, recovered in recovered_dict.items():
        if method_name != 'original':
            mse = np.mean((original - recovered) ** 2)
            results[f'{method_name}_mse'] = mse
            improvement = (results['corrupted_mse'] - mse) / results['corrupted_mse'] * 100
            results[f'{method_name}_improvement'] = improvement
    
    return results

