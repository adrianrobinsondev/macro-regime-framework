import numpy as np
import pandas as pd
from typing import Tuple, List, Optional

class RegimeAnalyzer:
    def __init__(self, cluster_count: int = 3):
        self.k = cluster_count
        self.pca_components = None
        self.mean_vec = None
        self.centroids = None

    def perform_pca(self, X: pd.DataFrame, variance_threshold: float = 0.95) -> Tuple[pd.DataFrame, float]:
        if X.shape[1] < 2:
            return X, 1.0
        self.mean_vec = X.mean(axis=0).values
        X_centered = X.values - self.mean_vec
        cov_matrix = np.cov(X_centered, rowvar=False)
        if np.ndim(cov_matrix) == 0: cov_matrix = np.array([[cov_matrix]])
        elif np.ndim(cov_matrix) == 1: cov_matrix = cov_matrix.reshape(1, 1)

        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        sorted_indices = np.argsort(eigenvalues)[::-1]
        sorted_eigenvalues = eigenvalues[sorted_indices]
        sorted_eigenvectors = eigenvectors[:, sorted_indices]

        total_var = np.sum(sorted_eigenvalues)
        explained_variance_ratio = sorted_eigenvalues / total_var
        cumulative_variance = np.cumsum(explained_variance_ratio)
        n_components = np.argmax(cumulative_variance >= variance_threshold) + 1
        self.pca_components = sorted_eigenvectors[:, :n_components]
        reduced_data = np.dot(X_centered, self.pca_components)
        return pd.DataFrame(reduced_data, index=X.index, columns=[f"PC{i+1}" for i in range(n_components)]), cumulative_variance[n_components-1]

    def perform_kmeans(self, X: pd.DataFrame, max_iters: int = 100) -> pd.Series:
        data = X.values
        np.random.seed(42)
        initial_indices = np.random.choice(data.shape[0], self.k, replace=False)
        self.centroids = data[initial_indices]

        for _ in range(max_iters):
            distances = np.sqrt(np.sum((data[:, np.newaxis, :] - self.centroids[np.newaxis, :, :])**2, axis=-1))
            labels = np.argmin(distances, axis=1)
            new_centroids = np.zeros_like(self.centroids)
            for i in range(self.k):
                cluster_points = data[labels == i]
                new_centroids[i] = cluster_points.mean(axis=0) if len(cluster_points) > 0 else self.centroids[i]
            if np.allclose(self.centroids, new_centroids): break
            self.centroids = new_centroids

        return pd.Series(np.argmin(np.sqrt(np.sum((data[:, np.newaxis, :] - self.centroids[np.newaxis, :, :])**2, axis=-1)), axis=1), index=X.index, name="market_state")

    def calculate_silhouette_score(self, X: pd.DataFrame, labels: pd.Series) -> float:
        data = X.values
        num_samples = data.shape[0]
        a, b = np.zeros(num_samples), np.zeros(num_samples)
        pairwise_distances = np.sqrt(np.sum((data[:, np.newaxis, :] - data[np.newaxis, :, :])**2, axis=-1))
        unique_labels = np.unique(labels)
        for i in range(num_samples):
            curr_lab = labels.iloc[i]
            same_mask = (labels == curr_lab); same_mask.iloc[i] = False
            a[i] = np.mean(pairwise_distances[i, same_mask.values]) if same_mask.sum() > 0 else 0
            neighbor_dists = [np.mean(pairwise_distances[i, (labels == l).values]) for l in unique_labels if l != curr_lab and (labels == l).sum() > 0]
            b[i] = min(neighbor_dists) if neighbor_dists else 0
        sil = (b - a) / np.maximum(a, b)
        return np.nan_to_num(sil).mean()

    def get_component_labels(self, original_features: pd.DataFrame) -> List[str]:
        if self.pca_components is None: return ["Component 1", "Component 2"]
        labels = []
        feature_names = original_features.columns
        for i in range(self.pca_components.shape[1]):
            loadings = np.abs(self.pca_components[:, i])
            top_feature_idx = np.argmax(loadings)
            labels.append(feature_names[top_feature_idx])
        while len(labels) < 2:
            labels.append("N/A")
        return labels[:2]

    def get_regime_characteristics(self, X: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
        """Calculates the average value of each feature per regime."""
        df = X.copy()
        df['regime'] = labels
        return df.groupby('regime').mean()
