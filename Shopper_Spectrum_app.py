import io

import pandas as pd
import plotly.express as px
import streamlit as st

import utils
from utils import RFM_COLUMNS, SEGMENT_COLORS, describe, money

st.set_page_config(page_title="Shopper Spectrum", layout="wide")


# ------------------------------------------------------------- data loading
@st.cache_resource
def load_artifacts():
    if not utils.artifacts_ready():
        return None
    try:
        return {key: utils.load_artifact(key) for key in utils.ARTIFACTS}
    except Exception:  # e.g. pickles built with a different scikit-learn version
        return None


def build_models_ui():
    """First-run helper so a fresh clone / cloud deploy works without a shell."""
    st.title("Shopper Spectrum")
    st.warning("Model files were not found. They are generated from the Online "
               "Retail dataset (one-time download of about 23 MB, takes a few minutes).")
    if st.button("Download dataset and build models", type="primary"):
        import generate_models
        import setup_data
        with st.status("Setting things up...", expanded=True) as status:
            setup_data.download_dataset(log=st.write)
            st.write("Training models...")
            generate_models.run()
            status.update(label="Done", state="complete")
        load_artifacts.clear()
        st.rerun()


A = load_artifacts()
if A is None:
    build_models_ui()
    st.stop()

pipeline, labels = A["pipeline"], A["cluster_labels"]
profiles, history = A["profiles"], A["history"]
product_map, neighbors, bought_together = A["product_map"], A["neighbors"], A["bought_together"]
dash, metrics = A["dashboard"], A["cluster_metrics"]

st.sidebar.title("Shopper Spectrum")
page = st.sidebar.radio("Select Module", ["Dashboard", "Customer Profile", "Clustering",
                                          "Recommendation", "Data Explorer"])
st.sidebar.caption("Data: UCI Online Retail (UK retailer, Dec 2010 - Dec 2011). Amounts in GBP.")


def recommendations_for(codes, limit=5):
    """Rank products related to a set of purchased items.

    Primary signal: market-basket rules (lift). If those do not cover the
    customer's items, fall back to item-item similarity.
    """
    owned = set(codes)
    scores = {}
    for code in codes:
        for other, _conf, lift in bought_together.get(code, []):
            if other not in owned:
                scores[other] = scores.get(other, 0.0) + lift
    source = "Market Basket Analysis"
    if not scores:
        source = "purchase-pattern similarity"
        for code in codes:
            for other, sim in neighbors.get(code, []):
                if other not in owned:
                    scores[other] = scores.get(other, 0.0) + sim
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return [code for code, _ in ranked], source


# ---------------------------------------------------------------- Dashboard
if page == "Dashboard":
    st.title("Store Performance Dashboard")
    k = dash["kpis"]
    st.caption(f"Period: {k['date_range'][0]} to {k['date_range'][1]}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Revenue", money(k["revenue"]))
    c2.metric("Orders", f"{k['orders']:,}")
    c3.metric("Customers", f"{k['customers']:,}")
    c4.metric("Products", f"{k['products']:,}")
    c5.metric("Avg. order value", money(k["avg_order_value"]))

    monthly = pd.DataFrame({"Month": list(dash["monthly_revenue"]),
                            "Revenue": list(dash["monthly_revenue"].values())})
    fig = px.line(monthly, x="Month", y="Revenue", markers=True, title="Monthly revenue")
    st.plotly_chart(fig, width="stretch")
    st.caption("The first month (Dec 2010) and last month (Dec 2011) are partial.")

    col1, col2 = st.columns(2)
    with col1:
        by = st.radio("Rank products by", ["Units sold", "Revenue"], horizontal=True)
        data = dash["top_products"] if by == "Units sold" else dash["top_products_revenue"]
        df_top = pd.DataFrame({"Product": list(data), by: list(data.values())})
        fig = px.bar(df_top, x=by, y="Product", orientation="h", color=by,
                     color_continuous_scale="Blues", title=f"Top 10 products by {by.lower()}")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
    with col2:
        df_c = pd.DataFrame({"Country": list(dash["transactions_by_country"]),
                             "Transactions": list(dash["transactions_by_country"].values())})
        fig = px.bar(df_c, x="Country", y="Transactions", color="Transactions",
                     color_continuous_scale="Teal", title="Top 10 countries by orders")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

    seg = pd.DataFrame(dash["segment_summary"])
    col3, col4 = st.columns(2)
    with col3:
        fig = px.pie(seg, names="Segment", values="Customers", color="Segment",
                     color_discrete_map=SEGMENT_COLORS, title="Customers by segment")
        st.plotly_chart(fig, width="stretch")
    with col4:
        fig = px.pie(seg, names="Segment", values="Revenue", color="Segment",
                     color_discrete_map=SEGMENT_COLORS, title="Revenue by segment")
        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------- Customer Profile
elif page == "Customer Profile":
    st.title("Customer Profile")
    st.write("Pick a customer to see their RFM profile, purchase history and recommendations. "
             "Click the box and type to search, or browse all customers in the **Data Explorer**.")
    f1, f2 = st.columns([1, 2])
    seg_filter = f1.selectbox("Filter by segment", ["All"] + sorted(profiles["Segment"].unique()))
    pool = profiles if seg_filter == "All" else profiles[profiles["Segment"] == seg_filter]
    pool = pool.sort_values("Monetary", ascending=False)
    segment_of = dict(zip(pool["CustomerID"], pool["Segment"]))
    cust_id = f2.selectbox(
        f"Customer ID ({len(pool):,} customers, biggest spenders first)",
        list(segment_of), index=None, placeholder="Choose or type a customer ID",
        format_func=lambda cid: f"{cid}  ·  {segment_of[cid]}",
    )

    if cust_id is not None:
        p = profiles[profiles["CustomerID"] == cust_id].iloc[0]

        st.header(f"Customer {cust_id}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Recency", f"{int(p['Recency'])} days")
        c2.metric("Frequency", f"{int(p['Frequency'])} orders")
        c3.metric("Monetary", money(p["Monetary"]))
        color = SEGMENT_COLORS.get(p["Segment"], "gray")
        c4.markdown(f"**Segment**<br><span style='color:{color};font-size:1.6rem;"
                    f"font-weight:700'>{p['Segment']}</span>", unsafe_allow_html=True)

        codes = history.get(cust_id, [])
        col_hist, col_rec = st.columns(2)
        with col_hist:
            st.subheader("Most-bought products")
            if codes:
                for code in codes:
                    st.markdown(f"- {describe(product_map, code)}")
            else:
                st.write("No item history found.")
        with col_rec:
            st.subheader("Recommended next")
            recs, source = recommendations_for(codes)
            if recs:
                st.caption(f"Based on {source}, strongest first.")
                for code in recs:
                    st.markdown(f"- **{describe(product_map, code)}**")
            else:
                st.write("No strong recommendations found.")

# --------------------------------------------------------------- Clustering
elif page == "Clustering":
    st.title("Customer Segmentation")
    tab1, tab2, tab3 = st.tabs(["Individual Prediction", "Batch Prediction", "How segments are built"])

    with tab1:
        st.subheader("Predict the segment of a single customer")
        recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30)
        frequency = st.number_input("Frequency (number of orders)", min_value=0, value=5)
        monetary = st.number_input("Monetary (total spend, GBP)", min_value=0.0, value=500.0)
        if st.button("Predict Segment"):
            row = pd.DataFrame([[recency, frequency, monetary]], columns=RFM_COLUMNS)
            segment = labels.get(int(pipeline.predict(row)[0]), "Unknown")
            msg = f"This customer belongs to: **{segment}**"
            {"High-Value": st.success, "At-Risk": st.error}.get(segment, st.info)(msg)

    with tab2:
        st.subheader("Batch prediction from CSV")
        st.write("Upload a CSV with `Recency`, `Frequency` and `Monetary` columns.")
        template = pd.DataFrame({"Recency": [10, 200], "Frequency": [12, 1], "Monetary": [5000.0, 120.0]})
        st.download_button("Download CSV template", template.to_csv(index=False).encode(),
                           "rfm_template.csv", "text/csv")
        uploaded = st.file_uploader("Choose a CSV file", type="csv")

        if uploaded is not None:
            try:
                df_batch = pd.read_csv(uploaded)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read the file: {exc}")
                st.stop()

            missing = [c for c in RFM_COLUMNS if c not in df_batch.columns]
            if missing:
                st.error(f"Missing required column(s): {missing}")
            else:
                numeric = df_batch[RFM_COLUMNS].apply(pd.to_numeric, errors="coerce")
                valid = numeric.notna().all(axis=1) & (numeric >= 0).all(axis=1)
                if not valid.all():
                    st.warning(f"{int((~valid).sum())} row(s) have missing, non-numeric or "
                               "negative values and will be marked 'Invalid input'.")
                st.dataframe(df_batch.head())

                if st.button("Run Batch Prediction"):
                    result = df_batch.copy()
                    result["Segment"] = "Invalid input"
                    if valid.any():
                        preds = pipeline.predict(numeric[valid])
                        result.loc[valid, "Segment"] = [labels.get(int(p), "Unknown") for p in preds]
                    st.success(f"Segmented {int(valid.sum()):,} customers.")
                    st.dataframe(result.head(20))
                    st.bar_chart(result["Segment"].value_counts())
                    st.download_button("Download results as CSV",
                                       result.to_csv(index=False).encode("utf-8"),
                                       "segmented_customers.csv", "text/csv")

    with tab3:
        st.subheader("Segment profiles")
        st.write("Average behaviour of the customers in each segment:")
        summary = profiles.groupby("Segment").agg(
            Customers=("CustomerID", "count"),
            Recency_days=("Recency", "mean"),
            Orders=("Frequency", "mean"),
            Spend=("Monetary", "mean"),
        ).round(1).sort_values("Spend", ascending=False)
        st.dataframe(summary)
        st.write("Recency, Frequency and Monetary are log-transformed and standardised, then "
                 "grouped with K-Means (k=4). Segment names come from each cluster's profile: "
                 "highest spend = High-Value, longest inactive = At-Risk.")
        fig = px.line(metrics, x="k", y="inertia", markers=True, title="Elbow curve (inertia)")
        st.plotly_chart(fig, width="stretch")
        fig = px.line(metrics, x="k", y="silhouette", markers=True, title="Silhouette score")
        st.plotly_chart(fig, width="stretch")
        st.caption("k=4 is chosen for business usefulness: k=2 only separates active from "
                   "inactive customers, while k=4 gives four actionable groups with a "
                   "similar silhouette to k=3 and k=5.")

# ----------------------------------------------------------- Recommendation
elif page == "Recommendation":
    st.title("Product Recommender")
    st.write("Pick a product to see what is bought with it and what similar customers like.")

    name_to_code = {}
    for code in neighbors:
        name_to_code.setdefault(describe(product_map, code), code)
    selected = st.selectbox("Search and select a product", sorted(name_to_code))

    if st.button("Recommend"):
        code = name_to_code[selected]
        col1, col2 = st.columns(2)
        with col1:
            st.write("### Frequently Bought Together")
            st.caption("Market Basket Analysis: items bought in the same order.")
            rules = bought_together.get(code, [])[:5]
            if not rules:
                st.write("No strong association rules for this item.")
            for other, conf, lift in rules:
                st.markdown(f"- **{describe(product_map, other)}** "
                            f"*(Confidence: {conf:.0%}, Lift: {lift:.1f})*")
        with col2:
            st.write("### Customers Also Liked")
            st.caption("Cosine similarity of customer purchase patterns.")
            sims = neighbors.get(code, [])[:5]
            if not sims:
                st.write("No similarity data for this item.")
            for other, score in sims:
                st.markdown(f"- **{describe(product_map, other)}** *(Similarity: {score:.2f})*")

# ------------------------------------------------------------ Data Explorer
elif page == "Data Explorer":
    st.title("Data Explorer")
    st.write("Browse the data behind the app. Use it to find valid Customer IDs and product codes.")
    tab_c, tab_p, tab_r = st.tabs(["Customers", "Products", "Association rules"])

    with tab_c:
        st.subheader(f"Customers ({len(profiles):,})")
        c1, c2 = st.columns([1, 1])
        segs = c1.multiselect("Segment", sorted(profiles["Segment"].unique()),
                              default=sorted(profiles["Segment"].unique()))
        id_query = c2.text_input("Search by Customer ID (partial is fine)")
        view = profiles[profiles["Segment"].isin(segs)][["CustomerID", "Segment", *RFM_COLUMNS]]
        if id_query:
            view = view[view["CustomerID"].astype(str).str.contains(id_query.strip())]
        view = view.sort_values("Monetary", ascending=False).round({"Monetary": 2})
        st.caption(f"{len(view):,} customers shown. Click a column header to sort. "
                   "Copy an ID into the Customer Profile page.")
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button("Download as CSV", view.to_csv(index=False).encode("utf-8"),
                           "customers.csv", "text/csv")

    with tab_p:
        st.subheader(f"Products ({len(product_map):,})")
        q = st.text_input("Search product name or code")
        prod = pd.DataFrame({"StockCode": list(product_map), "Description": list(product_map.values())})
        if q:
            mask = (prod["Description"].str.contains(q.strip(), case=False, regex=False)
                    | prod["StockCode"].str.contains(q.strip(), case=False, regex=False))
            prod = prod[mask]
        st.caption(f"{len(prod):,} products shown.")
        st.dataframe(prod.sort_values("Description"), hide_index=True, width="stretch")

    with tab_r:
        st.subheader("Frequently-bought-together rules")
        st.caption("Confidence = share of orders with the first item that also contain the second. "
                   "Lift > 1 means they are bought together more often than chance.")
        rules = pd.DataFrame(
            [(describe(product_map, a), describe(product_map, b), conf, lift)
             for a, lst in bought_together.items() for b, conf, lift in lst],
            columns=["If a customer buys", "They also buy", "Confidence", "Lift"],
        ).sort_values("Lift", ascending=False)
        st.dataframe(rules.round({"Confidence": 2, "Lift": 2}), hide_index=True, width="stretch")
