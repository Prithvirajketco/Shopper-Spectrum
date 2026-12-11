"""Shopper Spectrum: Streamlit Web Application for Customer Segmentation & Product Recommendations."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_option_menu import option_menu

from src.inference import (
    get_product_recommendations,
    load_artifacts,
    predict_customer_segment,
)

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: var(--text-color);
        opacity: 0.78;
        margin-bottom: 1.5rem;
    }
    .segment-card {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border-left: 6px solid;
        background-color: var(--secondary-background-color);
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.08);
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .rec-card {
        padding: 0.9rem 1.2rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background-color: var(--secondary-background-color);
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
        margin-bottom: 0.65rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .rec-rank {
        display: inline-block;
        background-color: #ff4b4b;
        color: #ffffff;
        font-weight: 700;
        border-radius: 6px;
        padding: 0.15rem 0.55rem;
        margin-right: 0.75rem;
        font-size: 0.85rem;
    }
    .rec-title {
        font-weight: 600;
        color: var(--text-color);
        font-size: 0.98rem;
    }
    .rec-score {
        font-weight: 600;
        color: #0f766e;
        background-color: #ccfbf1;
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        font-size: 0.85rem;
        white-space: nowrap;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_cached_artifacts():
    return load_artifacts()


artifacts = get_cached_artifacts()
kmeans = artifacts["kmeans"]
scaler = artifacts["scaler"]
cluster_labels = artifacts["cluster_labels"]
product_recs = artifacts["product_recs"]
upper_lookup = artifacts["upper_lookup"]
eda_summary = artifacts["eda_summary"]

# Sidebar navigation matching reference layout
with st.sidebar:
    selected_page = option_menu(
        menu_title="Home",
        options=["Clustering", "Recommendation"],
        icons=["people", "cart-check"],
        menu_icon="display",
        default_index=0,
        styles={
            "container": {"padding": "8px", "background-color": "transparent", "border-radius": "10px"},
            "menu-title": {"font-size": "18px", "font-weight": "600"},
            "icon": {"font-size": "16px"},
            "nav-link": {"font-size": "15px", "text-align": "left", "margin": "4px 0", "border-radius": "8px"},
            "nav-link-selected": {"background-color": "#ff4b4b", "color": "#ffffff", "font-weight": "600"},
        },
    )

    st.markdown("---")
    st.markdown("### Dataset Snapshot")
    st.caption(
        f"**Customers:** {eda_summary['unique_customers']:,}  \n"
        f"**Products:** {eda_summary['unique_products']:,}  \n"
        f"**Transactions:** {eda_summary['clean_rows']:,}  \n"
        f"**Model:** K-Means (`k={eda_summary['kmeans_k']}`) & Cosine CF"
    )


def render_clustering_page():
    st.markdown('<div class="main-header">Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Predict a customer\'s RFM segment (High-Value, Regular, Occasional, or At-Risk) '
        "using their Recency, Frequency, and Monetary profile.</div>",
        unsafe_allow_html=True,
    )

    col_form, col_ref = st.columns([1.2, 1], gap="large")

    with col_form:
        recency = st.number_input(
            "Recency (days since last purchase)",
            min_value=0,
            max_value=3650,
            value=30,
            step=1,
            help="Number of days elapsed since the customer's most recent order.",
        )
        frequency = st.number_input(
            "Frequency (number of purchases)",
            min_value=1,
            max_value=1000,
            value=5,
            step=1,
            help="Total number of distinct invoices/orders placed by the customer.",
        )
        monetary = st.number_input(
            "Monetary (total spend)",
            min_value=0.0,
            max_value=10000000.0,
            value=1500.00,
            step=50.0,
            format="%.2f",
            help="Total cumulative monetary spend across all orders.",
        )

        predict_clicked = st.button("Predict Cluster", type="primary")

        if predict_clicked:
            result = predict_customer_segment(
                recency=recency,
                frequency=frequency,
                monetary=monetary,
                kmeans=kmeans,
                scaler=scaler,
                cluster_labels=cluster_labels,
            )

            st.markdown(
                f"""
                <div class="segment-card" style="border-left-color: {result['color']};">
                    <div style="font-size: 0.85rem; opacity: 0.72; font-weight: 600;">
                        PREDICTED CLUSTER (ID: {result['cluster_id']})
                    </div>
                    <div style="font-size: 1.55rem; font-weight: 700; color: {result['color']}; margin: 0.2rem 0;">
                        {result['segment']} Shopper
                    </div>
                    <div style="font-size: 0.95rem; color: var(--text-color); opacity: 0.9;">
                        {result['description']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Cluster Avg Recency", f"{result['recency_mean']:.1f} days", delta=f"{recency - result['recency_mean']:+.1f}")
            m2.metric("Cluster Avg Frequency", f"{result['frequency_mean']:.1f} orders", delta=f"{frequency - result['frequency_mean']:+.1f}")
            m3.metric("Cluster Avg Monetary", f"{result['monetary_mean']:,.2f}", delta=f"{monetary - result['monetary_mean']:+,.2f}")

    with col_ref:
        st.subheader("Segment Benchmarks")
        profile_rows = []
        for cid, meta in cluster_labels.items():
            profile_rows.append({
                "Segment": meta["segment"],
                "Avg Recency (d)": meta["recency_mean"],
                "Avg Frequency": meta["frequency_mean"],
                "Avg Monetary": meta["monetary_mean"],
                "Customers": meta["customer_count"],
                "Share (%)": meta["share_pct"],
            })
        profile_df = pd.DataFrame(profile_rows).sort_values("Avg Monetary", ascending=False)
        st.dataframe(profile_df, hide_index=True, width="stretch")

        fig = go.Figure(
            data=[
                go.Bar(
                    x=profile_df["Segment"],
                    y=profile_df["Customers"],
                    marker_color=["#2a9d8f", "#457b9d", "#f4a261", "#e63946"],
                    text=profile_df["Share (%)"].apply(lambda s: f"{s:.1f}%"),
                    textposition="auto",
                )
            ]
        )
        fig.update_layout(
            title="Customer Distribution Across Segments",
            xaxis_title="Segment",
            yaxis_title="Customer Count",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig, width="stretch")


def render_recommendation_page():
    st.markdown('<div class="main-header">Product Recommender</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Enter a product name to retrieve the top 5 similar products '
        "computed via Item-Based Collaborative Filtering (Cosine Similarity).</div>",
        unsafe_allow_html=True,
    )

    if "product_query_input" not in st.session_state:
        st.session_state.product_query_input = "GREEN VINTAGE SPOT BEAKER"

    def _sync_catalog_choice():
        picked = st.session_state.catalog_picker
        if picked:
            st.session_state.product_query_input = picked

    product_list = sorted(product_recs.keys())
    col_input, col_pick = st.columns([2, 1.3], gap="large")

    with col_pick:
        chosen_from_list = st.selectbox(
            "Or browse catalog products:",
            options=[""] + product_list,
            index=0,
            key="catalog_picker",
            on_change=_sync_catalog_choice,
            help="Select any product from the catalog to populate the search box.",
        )

    with col_input:
        product_query = st.text_input(
            "Enter Product Name",
            key="product_query_input",
            placeholder="e.g., GREEN VINTAGE SPOT BEAKER",
        )
        recommend_clicked = st.button("Get Recommendations", type="primary")

    if recommend_clicked or chosen_from_list:
        res = get_product_recommendations(
            query=product_query,
            product_recs=product_recs,
            upper_lookup=upper_lookup,
            top_n=5,
        )

        if res["status"] == "found":
            st.success(f"Top 5 Recommended Products similar to **{res['matched_product']}**:")
            for idx, item in enumerate(res["recommendations"], start=1):
                st.markdown(
                    f"""
                    <div class="rec-card">
                        <div>
                            <span class="rec-rank">#{idx}</span>
                            <span class="rec-title">{item['product']}</span>
                        </div>
                        <span class="rec-score">Similarity: {item['score']:.4f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        elif res["status"] == "empty":
            st.warning("Please enter a product name before requesting recommendations.")
        else:
            st.error(f"No exact match found for '{product_query}'.")
            if res["suggestions"]:
                st.info("Did you mean one of these catalog products? Copy or select from the catalog dropdown:")
                for sug in res["suggestions"]:
                    st.markdown(f"- `{sug}`")


if selected_page == "Clustering":
    render_clustering_page()
else:
    render_recommendation_page()
