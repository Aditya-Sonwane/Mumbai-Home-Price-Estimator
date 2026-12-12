"""Paths and constants shared by the training script and the web app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "mumbai_house_prices.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

SEED = 42

# Columns every dataset must have (the Kaggle "Mumbai House Prices" schema).
REQUIRED_COLUMNS = ["bhk", "type", "locality", "area", "price", "price_unit", "region", "status", "age"]
UNIT_TO_LAKH = {"Cr": 100.0, "L": 1.0}          # 1 crore = 100 lakh

MIN_REGION_LISTINGS = 30     # regions with fewer listings are grouped as "Other" (too little data to learn from)
MIN_TYPE_LISTINGS = 30       # same rule for property types
TYPE_GROUPS = {"Villa": "Villa / House", "Independent House": "Villa / House"}
BHK_RANGE = (1, 6)
AREA_RANGE = (150, 10000)    # square feet
AREA_PER_BHK_RANGE = (120, 2500)
OUTLIER_SIGMAS = 4.0         # price-per-sq-ft this far from its region's typical level is treated as a listing error
