"""Data cleaning + model training pipeline for Shopper Spectrum.

Usage:  python generate_models.py [--data OnlineRetail.csv]

Writes the .pkl artifacts that the Streamlit app loads (see utils.ARTIFACTS).
"""
import argparse
import inspect
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from mlxtend.frequent_patterns import association_rules, fpgrowth
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import utils
from utils import RFM_COLUMNS, is_product_code

N_CLUSTERS = 4          # business-friendly number of segments (see evaluate_k)
K_RANGE = range(2, 9)   # candidates for the elbow / silhouette analysis
TOP_N_NEIGHBORS = 10    # similar items stored per product
BASKET_TOP_ITEMS = 500  # market basket is restricted to the best sellers
MIN_SUPPORT = 0.01
MIN_LIFT = 1.2
RANDOM_STATE = 42


# ----------------------------------------------------------------- cleaning
def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Return only valid, completed product purchases made by known customers."""
    df = df.copy()
    df = df.dropna(subset=["CustomerID", "Description"])
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()

    df = df[~df["InvoiceNo"].str.startswith("C")]               # cancellations
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]       # returns / free
    df = df[df["StockCode"].map(is_product_code)]               # POST, DOT, M, ...
    df = df.drop_duplicates()

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Description"] = df["Description"].astype(str).str.strip().str.upper()
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df.reset_index(drop=True)


def load_and_clean_data(filepath=utils.DATA_FILE) -> pd.DataFrame:
    print("Loading data...")
    dtypes = {"InvoiceNo": str, "StockCode": str}
    try:
        raw = pd.read_csv(filepath, dtype=dtypes, encoding="utf-8")
    except UnicodeDecodeError:
        raw = pd.read_csv(filepath, dtype=dtypes, encoding="latin1")
    print(f"Original shape: {raw.shape}")
    df = clean_transactions(raw)
    print(f"Cleaned shape:  {df.shape}")
    return df


# ---------------------------------------------------------------------- RFM
def create_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    print("Creating RFM features...")
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
    ).reset_index()
    return rfm


def _make_pipeline(n_clusters: int) -> Pipeline:
    # Frequency and Monetary are heavily right-skewed; log1p stops a handful of
    # huge wholesale buyers from dominating the clusters.
    return Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)),
    ])


def evaluate_k(rfm: pd.DataFrame, k_range=K_RANGE, sample_size=5000) -> pd.DataFrame:
    """Elbow (inertia) and silhouette score for each candidate k."""
    print("Evaluating number of clusters...")
    prep = Pipeline(_make_pipeline(2).steps[:-1])
    X = prep.fit_transform(rfm[RFM_COLUMNS])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=min(sample_size, len(X)),
                               random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
        print(f"  k={k}: inertia={km.inertia_:,.0f} silhouette={sil:.3f}")
    return pd.DataFrame(rows)


def assign_segment_labels(rfm: pd.DataFrame) -> dict:
    """Map cluster id -> business label using each cluster's RFM profile.

    High-Value = biggest spenders; At-Risk = longest since last purchase among
    the rest; Regular = the better spenders of what remains; the last cluster
    is Occasional Shopper.
    """
    summary = rfm.groupby("Cluster")[RFM_COLUMNS].mean()
    remaining = list(summary.index)
    rules = [("High-Value", "Monetary"), ("At-Risk", "Recency"),
             ("Regular", "Monetary"), ("Occasional Shopper", "Monetary")]
    labels = {}
    for name, column in rules:
        if not remaining:
            break
        winner = summary.loc[remaining, column].idxmax()
        labels[int(winner)] = name
        remaining.remove(winner)
    for leftover in remaining:  # only if n_clusters > 4
        labels[int(leftover)] = f"Segment {int(leftover)}"
    return labels


def train_segmentation_model(rfm: pd.DataFrame):
    print("Training segmentation model...")
    pipeline = _make_pipeline(N_CLUSTERS)
    rfm = rfm.copy()
    rfm["Cluster"] = pipeline.fit_predict(rfm[RFM_COLUMNS])
    labels = assign_segment_labels(rfm)
    rfm["Segment"] = rfm["Cluster"].map(labels)

    utils.save_artifact("pipeline", pipeline)
    utils.save_artifact("cluster_labels", labels)
    return pipeline, labels, rfm


# --------------------------------------------------- profiles and dashboard
def build_customer_history(df: pd.DataFrame, top_n=10) -> dict:
    counts = df.groupby(["CustomerID", "StockCode"]).size().reset_index(name="count")
    counts = counts.sort_values(["CustomerID", "count"], ascending=[True, False])
    top = counts.groupby("CustomerID").head(top_n)
    return top.groupby("CustomerID")["StockCode"].apply(list).to_dict()


def generate_dashboard_data(df: pd.DataFrame, rfm: pd.DataFrame) -> dict:
    print("Generating dashboard data...")
    orders = df["InvoiceNo"].nunique()
    revenue = float(df["Revenue"].sum())
    monthly = df.groupby(df["InvoiceDate"].dt.to_period("M"))["Revenue"].sum()
    seg = rfm.groupby("Segment").agg(Customers=("CustomerID", "count"),
                                     Revenue=("Monetary", "sum"))
    return {
        "kpis": {
            "revenue": revenue,
            "orders": int(orders),
            "customers": int(df["CustomerID"].nunique()),
            "products": int(df["StockCode"].nunique()),
            "avg_order_value": revenue / orders,
            "date_range": (df["InvoiceDate"].min().date().isoformat(),
                           df["InvoiceDate"].max().date().isoformat()),
        },
        "monthly_revenue": {str(k): float(v) for k, v in monthly.items()},
        "top_products": df.groupby("Description")["Quantity"].sum()
                          .nlargest(10).to_dict(),
        "top_products_revenue": df.groupby("Description")["Revenue"].sum()
                                  .nlargest(10).round(2).to_dict(),
        "transactions_by_country": df.groupby("Country")["InvoiceNo"].nunique()
                                     .nlargest(10).to_dict(),
        "segment_summary": seg.round(2).reset_index().to_dict("records"),
    }


# ------------------------------------------------------------- recommenders
def build_product_map(df: pd.DataFrame) -> dict:
    return df.groupby("StockCode")["Description"].agg(lambda s: s.mode().iloc[0]).to_dict()


def build_similar_items(df: pd.DataFrame, top_n=TOP_N_NEIGHBORS, chunk=500) -> dict:
    """Item-item cosine similarity on who-bought-what; keeps only the top_n
    neighbours per product instead of a full (items x items) matrix."""
    print("Building item similarity (top neighbours only)...")
    pairs = df[["StockCode", "CustomerID"]].drop_duplicates()
    items = pairs["StockCode"].astype("category")
    custs = pairs["CustomerID"].astype("category")
    codes = items.cat.categories.to_numpy()
    matrix = sp.csr_matrix(
        (np.ones(len(pairs)), (items.cat.codes, custs.cat.codes)),
        shape=(len(codes), len(custs.cat.categories)),
    )

    neighbors = {}
    for start in range(0, len(codes), chunk):
        sims = cosine_similarity(matrix[start:start + chunk], matrix)
        for row, i in enumerate(range(start, min(start + chunk, len(codes)))):
            sims[row, i] = 0.0  # exclude the item itself
            k = min(top_n, sims.shape[1] - 1)
            top = np.argpartition(-sims[row], k - 1)[:k]
            top = top[np.argsort(-sims[row, top])]
            neighbors[codes[i]] = [(codes[j], float(sims[row, j]))
                                   for j in top if sims[row, j] > 0]
    return neighbors


def _association_rules(frequent_itemsets, n_transactions):
    params = inspect.signature(association_rules).parameters
    kwargs = {"metric": "lift", "min_threshold": MIN_LIFT}
    if "num_itemsets" in params:  # required by newer mlxtend releases
        kwargs["num_itemsets"] = n_transactions
    return association_rules(frequent_itemsets, **kwargs)


def build_bought_together(df: pd.DataFrame) -> dict:
    """Market basket analysis -> {item: [(other_item, confidence, lift), ...]}."""
    print(f"Building market basket analysis (top {BASKET_TOP_ITEMS} items)...")
    top_items = df.groupby("StockCode")["InvoiceNo"].nunique().nlargest(BASKET_TOP_ITEMS).index
    pairs = df.loc[df["StockCode"].isin(top_items), ["InvoiceNo", "StockCode"]].drop_duplicates()
    basket = pd.crosstab(pairs["InvoiceNo"], pairs["StockCode"]).astype(bool)

    print("Running FP-Growth...")
    itemsets = fpgrowth(basket, min_support=MIN_SUPPORT, use_colnames=True, max_len=2)
    if itemsets.empty:
        print("Warning: no frequent itemsets at this support threshold.")
        return {}

    rules = _association_rules(itemsets, len(basket))
    rules = rules[(rules["antecedents"].map(len) == 1) & (rules["consequents"].map(len) == 1)]

    result: dict = {}
    for _, r in rules.sort_values("lift", ascending=False).iterrows():
        (a,), (c,) = tuple(r["antecedents"]), tuple(r["consequents"])
        result.setdefault(a, []).append((c, float(r["confidence"]), float(r["lift"])))
    print(f"Found {len(rules)} rules covering {len(result)} products.")
    return result


# --------------------------------------------------------------------- main
def run(data_path=utils.DATA_FILE) -> None:
    df = load_and_clean_data(data_path)

    rfm = create_rfm_features(df)
    metrics = evaluate_k(rfm)
    utils.save_artifact("cluster_metrics", metrics)
    _, labels, rfm = train_segmentation_model(rfm)

    utils.save_artifact("profiles", rfm)
    utils.save_artifact("history", build_customer_history(df))
    utils.save_artifact("dashboard", generate_dashboard_data(df, rfm))
    utils.save_artifact("product_map", build_product_map(df))
    utils.save_artifact("neighbors", build_similar_items(df))
    utils.save_artifact("bought_together", build_bought_together(df))

    print("\nSegment summary:")
    print(rfm.groupby("Segment")[RFM_COLUMNS].agg(["mean"]).round(1).assign(
        Customers=rfm.groupby("Segment").size()))
    print("\nModel generation complete.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(utils.DATA_FILE), help="path to OnlineRetail.csv")
    args = parser.parse_args(argv)
    try:
        run(args.data)
    except FileNotFoundError:
        sys.exit(f"Error: {args.data} not found. Run `python setup_data.py` first.")


if __name__ == "__main__":
    main()
