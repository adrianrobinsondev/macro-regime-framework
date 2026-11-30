# Macroeconomic Regime Analysis & Prediction Framework

This framework provides a professional, generalizable pipeline for analyzing macroeconomic indicators and their impact on equity market performance across multiple countries. It is designed for research reproducibility and ease of extension.

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or venv\\Scripts\\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration
The framework is fully config-driven via YAML.
- **API Key**: Add your `FRED_API_KEY` to a `.env` file in the root.
- **Study Settings**: Edit `config.yaml` to add new countries, update feature mappings, or tune hyperparameters (e.g., `cluster_count`, `autoencoder_latent_dim`).

### 3. Run the Comparative Study
To execute the full ablation study (PCA vs. Autoencoder across all countries and models):
```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/final_project_framework
python final_project_framework/run_comparative_study.py
```

## 🏗️ Architecture

The project follows a modular, config-driven architecture:

- **`config.yaml`**: Centralized settings for data sources and hyperparameters.
- **`src/data_loader.py`**: Handles acquisition from FRED API/Excel and implements **Z-score normalization** for neural network stability.
- **`src/regime_analyzer.py`**: Implements unsupervised learning (PCA, K-Means) and provides **dynamic feature attribution** to label regimes.
- **`src/autoencoder.py`**: A PyTorch-based non-linear feature extractor with a stabilized latent space.
- **`src/predictors.py`**: A suite of models: Linear (Ridge, Lasso, ElasticNet), Ensemble (Random Forest), and Temporal (LSTM).
- **`src/visualizer.py`**: Generates research-grade plots including **Composite Model Grids** and **Regime Maps**.
- **`src/orchestrator.py`**: The a-priori logic that wires the pipeline from data to visualization.

## 📊 Research Outputs & Evidence

Every run creates a timestamped folder in `results/run_YYYYMMDD_HHMMSS/` containing:

| Output | Description | Purpose |
| :--- | :--- | :--- |
| `comparative_study.csv` | Master metrics table (MAE, R2) | Quantitative Model Comparison |
| `regimes_[Country]_[Method].csv` | Average feature values per regime | **Regime Interpretation** (Evidence) |
| `regimes_[Country]_[Method].png` | 2D latent space scatter plots | Visualizing Market States |
| `grid_[Country].png` | Composite grid of all model predictions | Model-to-Model a-priori comparison |
| `comparison_[metric].png` | Global bar charts across countries | Cross-Country Analysis |

## 🧪 Ablation Study Design
The framework is specifically built to support an ablation study between:
- **Linear Features (PCA)**: Captures global variance.
- **Non-Linear Features (Autoencoder)**: Captures complex, hidden interactions.
- **Model Families**: Benchmarking traditional linear regression against deep learning (LSTM).
