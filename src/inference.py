"""Inference utilities for Shopper Spectrum Streamlit application."""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_artifacts(models_dir: Path = DEFAULT_MODELS_DIR) -> dict[str, Any]:
    """Load persisted K-Means model, scaler, cluster metadata, and product recommendations."""
    kmeans = joblib.load(models_dir / "kmeans_model.joblib")
    scaler = joblib.load(models_dir / "rfm_scaler.joblib")
    with open(models_dir / "cluster_labels.json", "r", encoding="utf-8") as f:
        cluster_labels = json.load(f)
    with open(models_dir / "product_recommendations.json", "r", encoding="utf-8") as f:
        product_recs = json.load(f)
    with open(models_dir / "eda_summary.json", "r", encoding="utf-8") as f:
        eda_summary = json.load(f)

    upper_lookup = {name.upper(): name for name in product_recs.keys()}
    return {
        "kmeans": kmeans,
        "scaler": scaler,
        "cluster_labels": cluster_labels,
        "product_recs": product_recs,
        "upper_lookup": upper_lookup,
        "eda_summary": eda_summary,
    }


def predict_customer_segment(
    recency: float,
    frequency: float,
    monetary: float,
    kmeans: Any,
    scaler: Any,
    cluster_labels: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Predict customer RFM cluster segment using log1p + StandardScaler + K-Means."""
    rfm_df = pd.DataFrame(
        [[max(0.0, float(recency)), max(0.0, float(frequency)), max(0.0, float(monetary))]],
        columns=["Recency", "Frequency", "Monetary"],
    )
    rfm_scaled = scaler.transform(np.log1p(rfm_df))
    cluster_id = int(kmeans.predict(rfm_scaled)[0])
    meta = cluster_labels[str(cluster_id)]
    return {
        "cluster_id": cluster_id,
        **meta,
    }


def get_product_recommendations(
    query: str,
    product_recs: dict[str, list[dict[str, Any]]],
    upper_lookup: dict[str, str],
    top_n: int = 5,
) -> dict[str, Any]:
    """Return top-N similar products for a product name, or close fuzzy/substring matches if not exact."""
    cleaned = query.strip().upper()
    if not cleaned:
        return {"status": "empty", "matched_product": None, "recommendations": [], "suggestions": []}

    if cleaned in upper_lookup:
        canonical = upper_lookup[cleaned]
        return {
            "status": "found",
            "matched_product": canonical,
            "recommendations": product_recs[canonical][:top_n],
            "suggestions": [],
        }

    # Substring matches first, then difflib close matches
    substr_matches = [name for upper, name in upper_lookup.items() if cleaned in upper][:8]
    if not substr_matches:
        close_upper = difflib.get_close_matches(cleaned, list(upper_lookup.keys()), n=6, cutoff=0.5)
        substr_matches = [upper_lookup[u] for u in close_upper]

    return {
        "status": "not_found",
        "matched_product": None,
        "recommendations": [],
        "suggestions": substr_matches,
    }
