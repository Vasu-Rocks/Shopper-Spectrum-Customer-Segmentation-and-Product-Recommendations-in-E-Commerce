"""Shared helpers for the Shopper Spectrum pipeline and the Streamlit app."""
import re
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "OnlineRetail.csv"

RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]

# Real products have a 5-digit stock code, optionally followed by letters
# (e.g. "85123A"). Everything else in the Online Retail data is a service line
# such as POST, DOT, M, D, BANK CHARGES, AMAZONFEE, CRUK, gift vouchers, ...
_PRODUCT_CODE_RE = re.compile(r"^\d{5}[A-Za-z]{0,2}$")

# Artifact names written by generate_models.py and read by the app.
ARTIFACTS = {
    "pipeline": "pipeline.pkl",
    "cluster_labels": "cluster_labels.pkl",
    "cluster_metrics": "cluster_metrics.pkl",
    "dashboard": "dashboard_data.pkl",
    "profiles": "customer_profiles.pkl",
    "history": "customer_history.pkl",
    "product_map": "product_map.pkl",
    "neighbors": "similar_items.pkl",
    "bought_together": "bought_together.pkl",
}

SEGMENT_COLORS = {
    "High-Value": "#2e9e5b",
    "Regular": "#e69f00",
    "Occasional Shopper": "#3b82c4",
    "At-Risk": "#d1495b",
}


def is_product_code(code) -> bool:
    """True for genuine merchandise stock codes, False for fees/postage/etc."""
    return bool(_PRODUCT_CODE_RE.match(str(code).strip()))


def artifact_path(key: str) -> Path:
    return BASE_DIR / ARTIFACTS[key]


def save_artifact(key: str, obj) -> None:
    joblib.dump(obj, artifact_path(key))


def load_artifact(key: str, default=None):
    path = artifact_path(key)
    if not path.exists():
        return default
    return joblib.load(path)


def artifacts_ready() -> bool:
    return all(artifact_path(k).exists() for k in ARTIFACTS)


def money(value: float) -> str:
    """The dataset is in GBP."""
    return f"£{value:,.2f}"


def describe(product_map: dict, code) -> str:
    return product_map.get(code, str(code))
