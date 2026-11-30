import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import os
from .config import HYPERPARAMETERS
from .data_loader import DataLoader
from .regime_analyzer import RegimeAnalyzer
from .autoencoder import AutoencoderTrainer
from .predictors import RFPredictor, LSTMPredictor, RidgePredictor, LassoPredictor, ElasticNetPredictor
from .visualizer import StudyVisualizer

class PipelineOrchestrator:
    def __init__(self, country_code: str = "US", results_dir: str = "results"):
        self.country_code = country_code
        self.loader = DataLoader(country_code)
        self.analyzer = RegimeAnalyzer(cluster_count=HYPERPARAMETERS.get("cluster_count", 3))
        self.ae_trainer = None
        self.results_dir = results_dir
        self.visualizer = StudyVisualizer(results_dir)

    def run_pipeline(self, target_df: pd.DataFrame, use_autoencoder: bool = False) -> Optional[Dict[str, Any]]:
        try:
            print(f"--- Starting Pipeline for {self.country_code} ({'Autoencoder' if use_autoencoder else 'PCA'}) ---")

            target_index = target_df.index
            macro_data = self.loader.load_data(target_index=target_index)
            common_idx = macro_data.index.intersection(target_df.index)
            if len(common_idx) == 0:
                print(f"No overlapping dates for {self.country_code}. Skipping.")
                return None
            macro_data = macro_data.loc[common_idx]
            target = target_df.loc[common_idx].squeeze()

            if use_autoencoder:
                print("Extracting features via Autoencoder...")
                self.ae_trainer = AutoencoderTrainer(
                    input_dim=macro_data.shape[1],
                    latent_dim=HYPERPARAMETERS.get("autoencoder_latent_dim", 4)
                )
                self.ae_trainer.train(macro_data, epochs=100)
                features = self.ae_trainer.extract_features(macro_data)
                method_name = "Autoencoder"
            else:
                print("Extracting features via PCA...")
                features, var_exp = self.analyzer.perform_pca(macro_data)
                method_name = f"PCA ({var_exp:.2%} variance)"

            labels = self.analyzer.perform_kmeans(features)

            regime_chars = self.analyzer.get_regime_characteristics(macro_data, labels)
            regime_chars.to_csv(os.path.join(self.results_dir, f"regimes_{self.country_code}_{method_name}.csv"))

            if not use_autoencoder:
                axis_labels = self.analyzer.get_component_labels(macro_data)
                xlabel, ylabel = axis_labels[0], axis_labels[1]
            else:
                axis_labels = self.ae_trainer.get_latent_labels(macro_data)
                xlabel, ylabel = axis_labels[0], axis_labels[1]

            self.visualizer.plot_regime_clusters(
                self.country_code, features, labels, method_name,
                xlabel=xlabel, ylabel=ylabel
            )

            full_features = pd.concat([features, labels.to_frame()], axis=1)
            split_idx = int(len(full_features) * 0.8)
            X_train, X_test = full_features.iloc[:split_idx], full_features.iloc[split_idx:]
            y_train, y_test = target.iloc[:split_idx], target.iloc[split_idx:]

            models = [
                RFPredictor(n_estimators=HYPERPARAMETERS.get("rf_estimators", 100)),
                RidgePredictor(alpha=HYPERPARAMETERS.get("ridge_alpha", 1.0)),
                LassoPredictor(alpha=HYPERPARAMETERS.get("lasso_alpha", 1.0)),
                ElasticNetPredictor(alpha=HYPERPARAMETERS.get("enet_alpha", 1.0)),
                LSTMPredictor(input_dim=full_features.shape[1])
            ]

            model_results = {}
            model_plots = {}
            for model in models:
                print(f"Training {model.name}...")
                model.train(X_train, y_train)
                preds = model.predict(X_test)

                if isinstance(model, LSTMPredictor):
                    y_test_eval = y_test.iloc[5:]
                else:
                    y_test_eval = y_test

                metrics = model.evaluate(y_test_eval, preds)
                self.visualizer.plot_prediction_accuracy(self.country_code, model.name, y_test, preds)
                model_results[model.name] = metrics
                model_plots[model.name] = (y_test, preds)

            self.visualizer.plot_model_grid(self.country_code, model_plots)

            return {
                "country": self.country_code,
                "method": method_name,
                "metrics": model_results,
                "regime_labels": labels
            }
        except Exception as e:
            print(f"Error in pipeline for {self.country_code}: {e}")
            import traceback
            traceback.print_exc()
            return None
