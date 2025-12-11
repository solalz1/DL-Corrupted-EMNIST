"""
Anomaly Detection Models for Altered EMNIST Dataset
Implements multiple techniques for unsupervised anomaly detection
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict
from tqdm import tqdm


class ConvAutoencoder(nn.Module):
    """
    Convolutional Autoencoder for image anomaly detection
    Uses reconstruction error as anomaly score
    Automatically adapts to input size (28x28 or 32x32)
    """
    
    def __init__(self, input_channels: int = 1, latent_dim: int = 64, input_size: int = 32):
        super(ConvAutoencoder, self).__init__()
        
        self.input_size = input_size
        
        # Encoder - works for both 28x28 and 32x32
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),  # 32x32 -> 16x16 or 28x28 -> 14x14
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16x16 -> 8x8 or 14x14 -> 7x7
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 8x8 -> 4x4 or 7x7 -> 4x4
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, latent_dim),
            nn.ReLU()
        )
        
        # Decoder - needs to reconstruct to original size
        if input_size == 32:
            # For 32x32 images
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 128 * 4 * 4),
                nn.ReLU(),
                nn.Unflatten(1, (128, 4, 4)),
                nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),  # 4x4 -> 8x8
                nn.ReLU(),
                nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # 8x8 -> 16x16
                nn.ReLU(),
                nn.ConvTranspose2d(32, input_channels, kernel_size=3, stride=2, padding=1, output_padding=1),  # 16x16 -> 32x32
                nn.Sigmoid()
            )
        else:
            # For 28x28 images (original)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 128 * 4 * 4),
                nn.ReLU(),
                nn.Unflatten(1, (128, 4, 4)),
                nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),  # 4x4 -> 7x7
                nn.ReLU(),
                nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # 7x7 -> 14x14
                nn.ReLU(),
                nn.ConvTranspose2d(32, input_channels, kernel_size=3, stride=2, padding=1, output_padding=1),  # 14x14 -> 28x28
                nn.Sigmoid()
            )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        return self.encoder(x)


class DenoisingAutoencoder(nn.Module):
    """
    Denoising Autoencoder - trained to remove noise/corruption
    More robust to corrupted data
    """
    
    def __init__(self, input_channels: int = 1, latent_dim: int = 128):
        super(DenoisingAutoencoder, self).__init__()
        
        # Encoder with batch normalization for stability
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 28x28 -> 14x14
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 7x7 -> 3x3
            
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, latent_dim),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (128, 4, 4)),
            
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),  # 4x4 -> 7x7
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # 7x7 -> 14x14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.ConvTranspose2d(32, input_channels, kernel_size=3, stride=2, padding=1, output_padding=1),  # 14x14 -> 28x28
            nn.Sigmoid()
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder (VAE) for anomaly detection
    Uses probabilistic latent space
    """
    
    def __init__(self, input_channels: int = 1, latent_dim: int = 32):
        super(VariationalAutoencoder, self).__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        self.fc_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(128 * 4 * 4, latent_dim)
        
        # Decoder
        self.decoder_fc = nn.Linear(latent_dim, 128 * 4 * 4)
        self.decoder_conv = nn.Sequential(
            nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, input_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        h = self.encoder_conv(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = self.decoder_fc(z)
        return self.decoder_conv(h)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def train_autoencoder(model: nn.Module, train_data: np.ndarray, 
                     epochs: int = 50, batch_size: int = 128,
                     learning_rate: float = 0.001,
                     device: str = 'cpu',
                     noise_factor: float = 0.0) -> Dict:
    """
    Train an autoencoder model
    
    Args:
        model: Autoencoder model
        train_data: Training data (N, C, H, W)
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: Device to train on
        noise_factor: Factor for adding noise (for denoising autoencoder)
        
    Returns:
        Dictionary containing training history
    """
    model = model.to(device)
    model.train()
    
    # Prepare data
    if len(train_data.shape) == 3:  # (N, H, W)
        train_data = train_data[:, np.newaxis, :, :]  # Add channel dimension
    
    train_tensor = torch.FloatTensor(train_data)
    train_dataset = TensorDataset(train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    history = {'loss': []}
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            data = batch[0].to(device)
            
            # Add noise if denoising
            if noise_factor > 0:
                noisy_data = data + noise_factor * torch.randn_like(data)
                noisy_data = torch.clamp(noisy_data, 0., 1.)
            else:
                noisy_data = data
            
            # Forward pass
            if isinstance(model, VariationalAutoencoder):
                reconstructed, mu, logvar = model(noisy_data)
                # VAE loss
                recon_loss = criterion(reconstructed, data)
                kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + 0.001 * kld_loss
            else:
                reconstructed = model(noisy_data)
                loss = criterion(reconstructed, data)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        history['loss'].append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
    
    return history


def compute_reconstruction_errors(model: nn.Module, data: np.ndarray, 
                                  device: str = 'cpu') -> np.ndarray:
    """
    Compute reconstruction errors for anomaly detection
    
    Args:
        model: Trained autoencoder
        data: Input data
        device: Device to use
        
    Returns:
        Array of reconstruction errors (one per sample)
    """
    model = model.to(device)
    model.eval()
    
    if len(data.shape) == 3:
        data = data[:, np.newaxis, :, :]
    
    data_tensor = torch.FloatTensor(data).to(device)
    
    with torch.no_grad():
        if isinstance(model, VariationalAutoencoder):
            reconstructed, _, _ = model(data_tensor)
        else:
            reconstructed = model(data_tensor)
    
    # Compute MSE per sample
    errors = torch.mean((data_tensor - reconstructed) ** 2, dim=(1, 2, 3))
    return errors.cpu().numpy()


def reconstruct_images(model: nn.Module, data: np.ndarray, 
                      device: str = 'cpu') -> np.ndarray:
    """
    Reconstruct images using trained model
    
    Args:
        model: Trained autoencoder
        data: Input data
        device: Device to use
        
    Returns:
        Reconstructed images
    """
    model = model.to(device)
    model.eval()
    
    if len(data.shape) == 3:
        data = data[:, np.newaxis, :, :]
    
    data_tensor = torch.FloatTensor(data).to(device)
    
    with torch.no_grad():
        if isinstance(model, VariationalAutoencoder):
            reconstructed, _, _ = model(data_tensor)
        else:
            reconstructed = model(data_tensor)
    
    return reconstructed.cpu().numpy()


class IsolationForestDetector:
    """
    Isolation Forest for anomaly detection
    Works well for detecting outliers in feature space
    """
    
    def __init__(self, contamination: float = 0.1, n_estimators: int = 100):
        """
        Args:
            contamination: Expected proportion of anomalies
            n_estimators: Number of trees
        """
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.pca = None
    
    def fit(self, data: np.ndarray, use_pca: bool = True, n_components: int = 50):
        """
        Fit the Isolation Forest model
        
        Args:
            data: Training data
            use_pca: Whether to use PCA for dimensionality reduction
            n_components: Number of PCA components
        """
        # Flatten images
        flat_data = data.reshape(len(data), -1)
        
        # Standardize
        flat_data = self.scaler.fit_transform(flat_data)
        
        # Optional PCA
        if use_pca:
            self.pca = PCA(n_components=n_components, random_state=42)
            flat_data = self.pca.fit_transform(flat_data)
            print(f"PCA explained variance ratio: {np.sum(self.pca.explained_variance_ratio_):.4f}")
        
        # Fit Isolation Forest
        self.model.fit(flat_data)
        print(f"Isolation Forest trained on {len(data)} samples")
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        """
        Predict anomalies (-1 for anomaly, 1 for normal)
        
        Args:
            data: Input data
            
        Returns:
            Predictions
        """
        flat_data = data.reshape(len(data), -1)
        flat_data = self.scaler.transform(flat_data)
        
        if self.pca is not None:
            flat_data = self.pca.transform(flat_data)
        
        return self.model.predict(flat_data)
    
    def score_samples(self, data: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores (lower = more anomalous)
        
        Args:
            data: Input data
            
        Returns:
            Anomaly scores
        """
        flat_data = data.reshape(len(data), -1)
        flat_data = self.scaler.transform(flat_data)
        
        if self.pca is not None:
            flat_data = self.pca.transform(flat_data)
        
        return self.model.score_samples(flat_data)


class StatisticalAnomalyDetector:
    """
    Statistical methods for anomaly detection
    Based on pixel statistics and distribution analysis
    """
    
    def __init__(self):
        self.mean_threshold = None
        self.std_threshold = None
        self.reference_mean = None
        self.reference_std = None
    
    def fit(self, data: np.ndarray, percentile: float = 95):
        """
        Fit statistical thresholds
        
        Args:
            data: Training data
            percentile: Percentile for threshold
        """
        # Compute per-image statistics
        flat_data = data.reshape(len(data), -1)
        means = np.mean(flat_data, axis=1)
        stds = np.std(flat_data, axis=1)
        
        # Store reference statistics
        self.reference_mean = np.mean(means)
        self.reference_std = np.mean(stds)
        
        # Set thresholds based on percentiles
        self.mean_threshold = np.percentile(np.abs(means - self.reference_mean), percentile)
        self.std_threshold = np.percentile(np.abs(stds - self.reference_std), percentile)
        
        print(f"Statistical thresholds set:")
        print(f"  Mean threshold: {self.mean_threshold:.4f}")
        print(f"  Std threshold: {self.std_threshold:.4f}")
    
    def score_samples(self, data: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores
        
        Args:
            data: Input data
            
        Returns:
            Anomaly scores (higher = more anomalous)
        """
        flat_data = data.reshape(len(data), -1)
        means = np.mean(flat_data, axis=1)
        stds = np.std(flat_data, axis=1)
        
        # Compute deviations
        mean_dev = np.abs(means - self.reference_mean) / (self.mean_threshold + 1e-8)
        std_dev = np.abs(stds - self.reference_std) / (self.std_threshold + 1e-8)
        
        # Combined score
        scores = mean_dev + std_dev
        return scores
    
    def predict(self, data: np.ndarray, threshold: float = 1.0) -> np.ndarray:
        """
        Predict anomalies
        
        Args:
            data: Input data
            threshold: Threshold for classification
            
        Returns:
            Predictions (-1 for anomaly, 1 for normal)
        """
        scores = self.score_samples(data)
        predictions = np.where(scores > threshold, -1, 1)
        return predictions

