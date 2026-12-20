import json
from pathlib import Path
import sys
import joblib
import numpy as np

# پیدا کردن ریشه پروژه و افزودن src/Models به sys.path برای باز کردن کلاس‌های دست‌ساز
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_SRC_DIR = PROJECT_ROOT / "src" / "Models"
if str(MODELS_SRC_DIR) not in sys.path:
  sys.path.insert(0, str(MODELS_SRC_DIR))

FEATURE_COLS = [
    "purchase_count_24h",
    "distinct_merchants_24h",
    "total_spend_irr",
    "mean_purchase_irr",
    "smallest_purchase_irr",
    "largest_purchase_irr",
    "purchase_span_minutes",
    "mean_gap_minutes",
    "shortest_gap_minutes",
    "longest_gap_minutes",
]

MODEL_PATH = PROJECT_ROOT / "saved_models" / "model_4_rbf.joblib"
_MODEL = joblib.load(MODEL_PATH)


def predict(historical_data, sample_json):
  sample = json.loads(sample_json)
  x = np.array([[sample[col] for col in FEATURE_COLS]], dtype=np.float64)
  pred = _MODEL.predict(x)[0]
  return int(pred)