"""Download the UCI Online Retail dataset and convert it to OnlineRetail.csv.

Usage:  python setup_data.py

Source: https://archive.ics.uci.edu/dataset/352/online+retail (CC BY 4.0, ~23 MB)
"""
import io
import sys
import urllib.request
import zipfile

import pandas as pd

from utils import DATA_FILE

DATASET_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
EXPECTED_COLUMNS = {
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
}


def download_dataset(force: bool = False, log=print) -> None:
    if DATA_FILE.exists() and not force:
        log(f"{DATA_FILE.name} already exists - skipping download.")
        return

    log("Downloading Online Retail dataset (~23 MB)...")
    with urllib.request.urlopen(DATASET_URL, timeout=120) as resp:
        payload = resp.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        xlsx_names = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
        if not xlsx_names:
            raise RuntimeError("The downloaded archive contains no .xlsx file.")
        log("Converting Excel -> CSV (this takes a minute)...")
        with zf.open(xlsx_names[0]) as fh:
            df = pd.read_excel(fh, dtype={"InvoiceNo": str, "StockCode": str})

    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise RuntimeError(f"Dataset is missing expected columns: {sorted(missing)}")

    df.to_csv(DATA_FILE, index=False, encoding="utf-8")
    log(f"Saved {len(df):,} rows to {DATA_FILE.name}")


if __name__ == "__main__":
    try:
        download_dataset()
    except Exception as exc:  # noqa: BLE001 - friendly CLI message
        sys.exit(f"Could not set up the dataset: {exc}")
