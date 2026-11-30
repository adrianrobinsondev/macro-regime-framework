import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from typing import List

class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 4):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim * 2), nn.ReLU(),
            nn.Linear(latent_dim * 2, latent_dim), # Removed ReLU here to prevent collapse
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2), nn.ReLU(),
            nn.Linear(latent_dim * 2, input_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

class AutoencoderTrainer:
    def __init__(self, input_dim: int, latent_dim: int = 4, lr: float = 1e-3):
        self.model = Autoencoder(input_dim, latent_dim)
        self.lr = lr
        self.input_dim, self.latent_dim = input_dim, latent_dim

    def train(self, X: pd.DataFrame, epochs: int = 50, batch_size: int = 32):
        X_tensor = torch.FloatTensor(X.values.copy())
        dataset = TensorDataset(X_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        criterion, optimizer = nn.MSELoss(), optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        for epoch in range(epochs):
            for batch in loader:
                inputs = batch[0]
                optimizer.zero_grad()
                loss = criterion(self.model(inputs), inputs)
                loss.backward(); optimizer.step()
        return 0.0

    def extract_features(self, X: pd.DataFrame) -> pd.DataFrame:
        self.model.eval()
        with torch.no_grad():
            latent = self.model.encode(torch.FloatTensor(X.values.copy()))
        return pd.DataFrame(latent.numpy(), index=X.index, columns=[f"AE_{i+1}" for i in range(self.latent_dim)])

    def get_latent_labels(self, X: pd.DataFrame) -> List[str]:
        """Identifies the most correlated raw feature for each latent dimension."""
        try:
            features = self.extract_features(X)
            labels = []
            for i in range(self.latent_dim):
                col_name = f"AE_{i+1}"
                correlations = X.corrwith(features[col_name]).abs()
                if correlations.dropna().empty:
                    labels.append(f"Latent_{i+1}")
                else:
                    top_feature = correlations.idxmax()
                    labels.append(top_feature)
            return labels
        except Exception:
            return [f"Latent_{i+1}" for i in range(self.latent_dim)]
