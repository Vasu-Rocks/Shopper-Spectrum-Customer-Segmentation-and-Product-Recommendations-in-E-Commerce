# Shopper Spectrum: E-Commerce Customer CRM & Recommender

Shopper Spectrum is an end-to-end Machine Learning web application designed to help e-commerce businesses understand their customers better and increase sales through personalized recommendations. 

Built with Streamlit, Scikit-Learn and mlxtend, this project processes raw transaction data to build a robust Customer Relationship Management (CRM) dashboard.

**Live demo:** https://nrubqwac9wxuhyundha5rd.streamlit.app/

---

## Key Features

*   Store Performance Dashboard : Headline KPIs (revenue, orders, customers, average order value), monthly revenue trend, top products (by units or revenue), top countries and customer/revenue share by segment, visualized with Plotly.
*   Customer Profile : Pick any customer from a searchable list (or filter by segment) to get a view of their purchasing behavior. View their RFM (Recency, Frequency, Monetary) stats, their assigned value segment, their complete purchase history, and receive personalized recommendations ranked by association strength.
*   Data Explorer : Browse and search every customer (with segment and RFM values), every product, and the association rules, and download the customer table as CSV. Use it to find valid Customer IDs for the Customer Profile page.
*   Customer Segmentation : Uses K-Means clustering on log-transformed RFM values to group customers into segments (`High-Value`, `Regular`, `Occasional Shopper`, `At-Risk`). Segment names are derived from each cluster's behaviour (highest spend = High-Value, longest inactive = At-Risk). The app also shows the elbow and silhouette analysis behind the choice of k.
    *   Individual Prediction: Enter manual RFM values to instantly predict a customer's segment.
    *   Batch Prediction: Upload a CSV of RFM values (a template is provided) to segment thousands of customers at once. Invalid rows are flagged instead of crashing the run.
*   Advanced Product Recommender : 
    *   Frequently Bought Together: Uses Market Basket Analysis (FP-Growth algorithm) to find strong association rules between items in the exact same cart.
    *   Customers Also Liked: Uses Cosine Similarity to recommend products based on broader customer purchase patterns.

---

## Screenshots

### 1. Store Performance Dashboard
<img width="1599" height="764" alt="Screenshot 2026-07-16 213209" src="https://github.com/user-attachments/assets/10fff3da-81b7-4901-b67d-e5331e7e9b3c" />



### 2. Customer Profile & CRM
<img width="1599" height="742" alt="Screenshot 2026-07-16 213313" src="https://github.com/user-attachments/assets/67b834b2-3b8d-4f4a-a3a5-48dd51a31175" />
<img width="1591" height="761" alt="Screenshot 2026-07-16 213329" src="https://github.com/user-attachments/assets/14765032-fbca-4029-b155-f5f5fc371cb7" />



### 3. Advanced Recommender
<img width="1585" height="754" alt="Screenshot 2026-07-16 213413" src="https://github.com/user-attachments/assets/54b6a98c-5f54-4ecc-b4a2-495e09860e7a" />

---

## Technology Stack

*   Frontend : [Streamlit](https://streamlit.io/)
*   Machine Learning : [Scikit-learn](https://scikit-learn.org/) (KMeans, StandardScaler, Cosine Similarity), [mlxtend](http://rasbt.github.io/mlxtend/) (FP-Growth, Association Rules)
*   Data Manipulation : Pandas, NumPy, SciPy
*   Visualization : Plotly

---

## Project Architecture

| File | Purpose |
|------|---------|
| `setup_data.py` | Downloads the UCI Online Retail dataset (~23 MB) and writes `OnlineRetail.csv`. |
| `generate_models.py` | Cleaning, RFM features, K-Means pipeline, market basket analysis, item similarity; exports the `.pkl` artifacts. |
| `Shopper_Spectrum_app.py` | Streamlit app that loads the artifacts (no heavy processing at runtime). |
| `utils.py` | Shared constants and helpers. |
| `tests/` | Pytest suite for cleaning, RFM, segment labelling and recommenders. |

### Data cleaning
Rows are removed when they have no CustomerID, belong to a cancelled invoice (`C...`), have zero/negative quantity or price, are exact duplicates, or are **not real products** (postage, bank charges, Amazon fees, manual adjustments, gift vouchers). This leaves about 391k rows and 4,334 customers.

### Modelling notes
*   **Segmentation:** `log1p` -> `StandardScaler` -> `KMeans(k=4)`. The log transform is needed because spend and frequency are heavily skewed. Silhouette scores for k=2..8 are 0.43, 0.34, 0.34, 0.32, 0.31, 0.31, 0.30; k=2 only separates active from inactive customers, so k=4 is used for actionable segments.
*   **Frequently Bought Together:** FP-Growth on the 500 best-selling products (min support 1%, lift >= 1.2), keeping single-item rules.
*   **Customers Also Liked:** item-item cosine similarity on who bought what; only the top 10 neighbours per product are stored, which keeps the artifact under 1 MB.

---

## Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/Vasu-Rocks/Shopper-Spectrum-Customer-Segmentation-and-Product-Recommendations-in-E-Commerce.git
cd Shopper-Spectrum-Customer-Segmentation-and-Product-Recommendations-in-E-Commerce
```

### 2. Install dependencies
Use a virtual environment (Python 3.10+).
```bash
pip install -r requirements.txt
```

### 3. Get the data and build the models
```bash
python setup_data.py       # downloads OnlineRetail.csv (~1 min)
python generate_models.py  # trains everything (~40 s)
```
You can skip this step: if the model files are missing, the app shows a **Download dataset and build models** button that does both.

### 4. Launch the app
```bash
streamlit run Shopper_Spectrum_app.py
```

### Run the tests
```bash
pip install -r requirements-dev.txt
pytest
```

---

## Future Enhancements
*   Customer Lifetime Value prediction.
*   Time-series forecasting for inventory demand.
*   Cohort and churn analysis.
*   SQL backend (SQLite) for datasets that do not fit in memory.

## Dataset
[Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), UCI Machine Learning Repository (CC BY 4.0). Transactions of a UK online gift retailer, Dec 2010 - Dec 2011. Amounts are in GBP.
