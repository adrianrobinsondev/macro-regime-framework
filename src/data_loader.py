import requests
import pandas as pd
import os
from typing import Dict, Optional, List, Tuple
from .config import FRED_API_KEY, COUNTRY_PROFILES

class DataLoader:
    BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

    def __init__(self, country_code: str = "US"):
        if country_code not in COUNTRY_PROFILES:
            raise ValueError(f"Country code {country_code} not supported.")
        self.country_code = country_code
        self.profile = COUNTRY_PROFILES[country_code]

    def fetch_fred_series(self, series_id: str, name: str, start_date: str = "2000-01-01") -> Optional[pd.DataFrame]:
        if not FRED_API_KEY:
            return None
        params = {"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json", "observation_start": start_date}
        try:
            response = requests.get(self.BASE_URL, params=params)
            if response.status_code != 200: return None
            data = response.json()
            df = pd.DataFrame(data['observations'])
            df['date'] = pd.to_datetime(df['date'])
            df['value'] = pd.to_numeric(df['value'], errors='coerce')
            return df[['date', 'value']].rename(columns={'value': name}).set_index('date')
        except Exception: return None

    def _load_from_local(self) -> pd.DataFrame:
        file_path = self.profile.get("file_path")
        if not file_path: raise ValueError("No local file path defined.")

        # Resolve path relative to the framework root
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        full_path = os.path.join(project_root, file_path)

        if not os.path.exists(full_path):
            raise FileNotFoundError(f"File not found: {full_path}")

        df = pd.read_excel(full_path)
        date_col = next((col for col in df.columns if 'date' in col.lower()), df.columns[0])
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)

        var_map = self.profile["variables"]
        cols_to_keep = [v for v in var_map.values() if v in df.columns]
        df = df[cols_to_keep].rename(columns={v: k for k, v in var_map.items()})
        return df

    def load_data(self, target_index: Optional[pd.Index] = None) -> pd.DataFrame:
        if self.profile.get("source") == "fred":
            all_series = []
            for name, sid in self.profile["variables"].items():
                series_df = self.fetch_fred_series(sid, name)
                if series_df is not None: all_series.append(series_df)
            if not all_series: raise RuntimeError(f"No data for {self.country_code}")
            df = pd.concat(all_series, axis=1).sort_index()
        else:
            df = self._load_from_local()

        if target_index is not None:
            df = df.reindex(target_index).ffill().bfill()

        # Z-score normalization: Essential for Autoencoders/LSTMs
        df_norm = (df - df.mean()) / df.std()
        return df_norm.fillna(0)
