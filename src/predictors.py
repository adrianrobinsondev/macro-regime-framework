import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score
import torch
import torch.nn as nn
from typing import Tuple, Dict

class BasePredictor(ABC):
    def __init__(self, name: str):
        self.name = name
        self.model = None

    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series): pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: pass

    def evaluate(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        return {"MAE": mean_absolute_error(y_true, y_pred), "R2": r2_score(y_true, y_pred)}

class RFPredictor(BasePredictor):
    def __init__(self, n_estimators=100):
        super().__init__("RandomForest")
        self.model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    def train(self, X, y): self.model.fit(X, y)
    def predict(self, X): return self.model.predict(X)

class RidgePredictor(BasePredictor):
    def __init__(self, alpha=1.0):
        super().__init__("Ridge")
        self.model = Ridge(alpha=alpha)
    def train(self, X, y): self.model.fit(X, y)
    def predict(self, X): return self.model.predict(X)

class LassoPredictor(BasePredictor):
    def __init__(self, alpha=1.0):
        super().__init__("Lasso")
        self.model = Lasso(alpha=alpha)
    def train(self, X, y): self.model.fit(X, y)
    def predict(self, X): return self.model.predict(X)

class ElasticNetPredictor(BasePredictor):
    def __init__(self, alpha=1.0, l1_ratio=0.5):
        super().__init__("ElasticNet")
        self.model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
    def train(self, X, y): self.model.fit(X, y)
    def predict(self, X): return self.model.predict(X)

class LSTMPredictor(BasePredictor):
    def __init__(self, input_dim, hidden_dim=64, layers=2, lr=1e-3):
        super().__init__("LSTM")
        self.input_dim, self.hidden_dim, self.layers, self.lr = input_dim, hidden_dim, layers, lr
        self.lstm = nn.LSTM(input_dim, hidden_dim, layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

    def train(self, X, y, epochs=50, batch_size=32):
        X_seq, y_seq = self._create_sequences(X, y)
        X_t, y_t = torch.FloatTensor(X_seq), torch.FloatTensor(y_seq).view(-1, 1)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
        criterion, optimizer = nn.MSELoss(), torch.optim.Adam(self.parameters(), lr=self.lr)
        self.model_train = True
        for _ in range(epochs):
            for batch in loader:
                inputs, targets = batch
                optimizer.zero_grad()
                loss = criterion(self.forward(inputs), targets)
                loss.backward(); optimizer.step()

    def predict(self, X):
        X_seq, _ = self._create_sequences(X, pd.Series(np.zeros(len(X)), index=X.index))
        with torch.no_grad():
            return self.forward(torch.FloatTensor(X_seq)).numpy().flatten()

    def _create_sequences(self, X, y, window=5):
        X_v, y_v = X.values, y.values
        X_s, y_s = [], []
        for i in range(len(X_v) - window):
            X_s.append(X_v[i:i+window])
            y_s.append(y_v[i+window])
        return np.array(X_s), np.array(y_s)

    def parameters(self): return list(self.lstm.parameters()) + list(self.fc.parameters())
