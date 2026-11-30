import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from typing import Dict, Tuple

class StudyVisualizer:
    """
    Generates professional visualizations for the comparative study results.
    """

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def plot_metrics_comparison(self, results_df: pd.DataFrame):
        """Generates bar charts comparing MAE and R2 across models and features."""
        metrics = ["MAE", "R2"]
        for metric in metrics:
            plt.figure(figsize=(12, 6))
            sns.barplot(data=results_df, x="Country", y=metric, hue="Model", errorbar=None)
            plt.title(f"Comparison of {metric} across Models and Countries")
            plt.ylabel(metric)
            plt.legend(title="Model", bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, f"comparison_{metric.lower()}.png"))
            plt.close()

    def plot_prediction_accuracy(self, country: str, model_name: str, y_true: pd.Series, y_pred: np.ndarray):
        """Plots Actual vs Predicted values for a specific model and country."""
        if len(y_pred) < len(y_true):
            diff = len(y_true) - len(y_pred)
            y_true = y_true.iloc[diff:]

        plt.figure(figsize=(12, 5))
        plt.plot(y_true.index, y_true.values, label="Actual", color="black", alpha=0.6)
        plt.plot(y_true.index, y_pred, label=f"Predicted ({model_name})", color="blue", linewidth=1.5)
        plt.title(f"Actual vs Predicted Returns: {country} ({model_name})")
        plt.xlabel("Date")
        plt.ylabel("Returns")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f"pred_{country}_{model_name}.png"))
        plt.close()

    def plot_model_grid(self, country: str, model_data: Dict[str, Tuple[pd.Series, np.ndarray]]):
        """Creates a composite grid of Actual vs Predicted plots for all models of a country."""
        models = list(model_data.keys())
        n_models = len(models)
        cols = 3
        rows = (n_models + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
        axes = axes.flatten() if n_models > 1 else [axes]

        for i, model_name in enumerate(models):
            y_true, y_pred = model_data[model_name]
            if len(y_pred) < len(y_true):
                diff = len(y_true) - len(y_pred)
                y_true_plot = y_true.iloc[diff:]
            else:
                y_true_plot = y_true

            axes[i].plot(y_true_plot.index, y_true_plot.values, label="Actual", color="black", alpha=0.6)
            axes[i].plot(y_true_plot.index, y_pred, label=f"Pred", color="blue", linewidth=1.5)
            axes[i].set_title(f"{model_name}")
            axes[i].set_xlabel("Date")
            axes[i].set_ylabel("Returns")
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        plt.suptitle(f"Model Performance Comparison: {country}", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(self.output_dir, f"grid_{country}.png"))
        plt.close()

    def plot_regime_clusters(self, country: str, features: pd.DataFrame, labels: pd.Series, method: str, xlabel: str = "Component 1", ylabel: str = "Component 2"):
        """Plots the 2D latent space and the identified regimes."""
        plt.figure(figsize=(8, 6))
        x = features.iloc[:, 0] if features.shape[1] >= 1 else np.zeros(len(features))
        y = features.iloc[:, 1] if features.shape[1] >= 2 else np.zeros(len(features))

        scatter = plt.scatter(x, y, c=labels, cmap='viridis', s=10, alpha=0.5)
        plt.colorbar(scatter, label="Regime ID")
        plt.title(f"Market Regimes: {country} ({method})")
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f"regimes_{country}_{method}.png"))
        plt.close()
