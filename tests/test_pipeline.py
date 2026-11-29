import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generate_models as gm  # noqa: E402
from utils import is_product_code  # noqa: E402


def make_raw():
    rows = [
        # InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
        ("1001", "85123A", "heart light", 2, "2011-01-01 10:00", 3.0, 1.0, "UK"),
        ("1001", "22423", "cake stand", 1, "2011-01-01 10:00", 10.0, 1.0, "UK"),
        ("1002", "85123A", "heart light", 1, "2011-02-01 10:00", 3.0, 2.0, "UK"),
        ("1002", "22423", "cake stand", 1, "2011-02-01 10:00", 10.0, 2.0, "UK"),
        ("C1003", "22423", "cake stand", -1, "2011-02-02 10:00", 10.0, 2.0, "UK"),  # cancelled
        ("1004", "POST", "postage", 1, "2011-02-03 10:00", 18.0, 2.0, "UK"),       # not a product
        ("1005", "85123A", "heart light", 1, "2011-02-03 10:00", 3.0, None, "UK"),  # no customer
        ("1006", "22423", "cake stand", 1, "2011-02-04 10:00", 0.0, 3.0, "UK"),     # free item
    ]
    cols = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
            "UnitPrice", "CustomerID", "Country"]
    return pd.DataFrame(rows, columns=cols)


@pytest.mark.parametrize("code,expected", [
    ("85123A", True), ("22423", True), ("POST", False), ("DOT", False),
    ("M", False), ("BANK CHARGES", False), ("AMAZONFEE", False), ("gift_0001_20", False),
])
def test_is_product_code(code, expected):
    assert is_product_code(code) is expected


def test_clean_transactions_drops_noise():
    clean = gm.clean_transactions(make_raw())
    assert len(clean) == 4
    assert set(clean["StockCode"]) == {"85123A", "22423"}
    assert clean["CustomerID"].dtype.kind == "i"
    assert (clean["Revenue"] > 0).all()


def test_rfm_values():
    rfm = gm.create_rfm_features(gm.clean_transactions(make_raw())).set_index("CustomerID")
    assert rfm.loc[1, "Frequency"] == 1
    assert rfm.loc[1, "Monetary"] == pytest.approx(16.0)
    assert rfm.loc[1, "Recency"] > rfm.loc[2, "Recency"]  # customer 2 bought later


def test_segment_labels_are_unique_and_sensible():
    rfm = pd.DataFrame({
        "Cluster":   [0, 1, 2, 3],
        "Recency":   [5, 300, 60, 20],
        "Frequency": [30, 1, 4, 2],
        "Monetary":  [9000, 200, 1500, 500],
    })
    labels = gm.assign_segment_labels(rfm)
    assert sorted(labels.values()) == ["At-Risk", "High-Value", "Occasional Shopper", "Regular"]
    assert labels[0] == "High-Value"
    assert labels[1] == "At-Risk"
    assert labels[2] == "Regular"


def test_segmentation_pipeline_predicts_raw_rfm():
    rng = np.random.default_rng(0)
    rfm = pd.DataFrame({
        "CustomerID": range(200),
        "Recency": rng.integers(1, 365, 200),
        "Frequency": rng.integers(1, 30, 200),
        "Monetary": rng.uniform(20, 9000, 200),
    })
    pipe = gm._make_pipeline(4).fit(rfm[["Recency", "Frequency", "Monetary"]])
    preds = pipe.predict(pd.DataFrame([[10, 5, 500.0]], columns=["Recency", "Frequency", "Monetary"]))
    assert preds.shape == (1,)


def test_similar_items_and_bought_together(monkeypatch):
    # 30 customers each buy A+B together, 30 buy C+D together -> strong pair structure
    rows = []
    for i in range(60):
        pair = ("11111", "22222") if i < 30 else ("33333", "44444")
        for code in pair:
            rows.append((f"inv{i}", code, "x", 1, "2011-01-01", 1.0, 100 + i, "UK"))
    df = gm.clean_transactions(pd.DataFrame(rows, columns=[
        "InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
        "UnitPrice", "CustomerID", "Country"]))

    neighbors = gm.build_similar_items(df, top_n=3)
    assert neighbors["11111"][0][0] == "22222"
    assert neighbors["11111"][0][1] == pytest.approx(1.0)

    monkeypatch.setattr(gm, "BASKET_TOP_ITEMS", 10)
    rules = gm.build_bought_together(df)
    assert rules["11111"][0][0] == "22222"
    assert rules["33333"][0][0] == "44444"
