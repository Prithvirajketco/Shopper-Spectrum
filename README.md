# Shopper Spectrum: Customer Segmentation & Product Recommendations

End-to-end E-Commerce analytics project built with **RFM Customer Segmentation (K-Means Clustering)** and **Item-Based Collaborative Filtering (Cosine Similarity)**, delivered with an executed Jupyter Notebook and an interactive Streamlit web application.

## Project Structure

- [Shopper_Spectrum_Analysis.ipynb](Shopper_Spectrum_Analysis.ipynb) — Complete, executed analysis notebook covering data audit, preprocessing, EDA visualizations, RFM clustering comparisons (K-Means, Agglomerative, DBSCAN), item-based collaborative filtering, and model export.
- [app.py](app.py) — Interactive Streamlit web application with **Clustering** (RFM segment prediction) and **Recommendation** (top-5 product recommendations) modules.
- [src/inference.py](src/inference.py) — Shared inference helpers for loading saved models and computing real-time segment predictions and product recommendations.
- [tests/test_inference.py](tests/test_inference.py) — Unit tests verifying RFM segmentation profiles and collaborative filtering lookups.
- `data/online_retail.csv` — Online retail transaction dataset (2022–2023).
- `models/` — Saved `kmeans_model.joblib`, `rfm_scaler.joblib`, `cluster_labels.json`, `product_recommendations.json`, and `eda_summary.json`.
- [requirements.txt](requirements.txt) — Python dependencies.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

3. **Launch the Streamlit app:**
   ```bash
   python -m streamlit run app.py
   ```
