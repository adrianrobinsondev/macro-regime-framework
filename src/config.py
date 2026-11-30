import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Load YAML config
config_path = Path(__file__).parent / "../config.yaml"
with open(config_path, 'r') as f:
    _config = yaml.safe_load(f)

# Handle API key from environment or YAML
FRED_API_KEY = os.getenv("FRED_API_KEY") or _config.get("fred_api_key")

COUNTRY_PROFILES = _config.get("country_profiles", {})
HYPERPARAMETERS = _config.get("hyperparameters", {})
