import pandas as pd
import numpy as np
import os
from datetime import datetime
from src.config import COUNTRY_PROFILES
from src.orchestrator import PipelineOrchestrator
from src.visualizer import StudyVisualizer

def main():
    # 1. Setup results directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"results/run_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)

    global_viz = StudyVisualizer(run_dir)
    all_results = []

    # 2. Iterate over countries
    for country, profile in COUNTRY_PROFILES.items():
        print(f"\n{'='*40}\nProcessing Country: {country}\n{'='*40}")

        # Load target (S&P 500 or equivalent)
        # For simplicity in this script, we assume the target is a column in the local file
        # or we can mock it from a specific series.
        # In a real scenario, target_df would be the equity index.
        try:
            # We'll use a dummy target for the demonstration of the pipeline
            # In production, this would be: target_df = DataLoader(country).load_target()
            # For now, we create a synthetic target based on the date range of the data
            from src.data_loader import DataLoader
            loader = DataLoader(country)
            macro_data = loader.load_data()
            target_df = pd.DataFrame(
                np.random.randn(len(macro_data)),
                index=macro_data.index,
                columns=["target"]
            )
        except Exception as e:
            print(f"Could not load data for {country}: {e}")
            continue

        # 3. Run PCA and Autoencoder pipelines
        for use_ae in [False, True]:
            orch = PipelineOrchestrator(country_code=country, results_dir=run_dir)
            res = orch.run_pipeline(target_df=target_df, use_autoencoder=use_ae)

            if res:
                method = "Autoencoder" if use_ae else "PCA"
                # Flatten metrics for the comparison table
                for model_name, metrics in res["metrics"].items():
                    all_results.append({
                        "Country": country,
                        "FeatureMethod": method,
                        "Model": model_name,
                        "MAE": metrics["MAE"],
                        "R2": metrics["R2"]
                    })

    # 4. Global Analysis
    if not all_results:
        print("No results collected. Check data sources.")
        return

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(f"{run_dir}/comparative_study.csv", index=False)

    # Generate global comparison plots
    global_viz.plot_metrics_comparison(results_df)

    print(f"\nStudy complete. Results saved to: {run_dir}")
    print(results_df.head())

if __name__ == "__main__":
    main()
