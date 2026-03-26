from __future__ import annotations

import textwrap
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.data import DataConfig, dataset_summary, get_data
from src.features import (
    build_customer_features,
    build_product_clusters,
    make_feature_vector,
    top_terms_per_cluster,
)
from src.intelligence import (
    build_customer_intelligence,
    derive_product_cluster_names,
    get_customer_profile,
    select_targets,
)
from src.models import train_and_evaluate
from src.viz import build_wordcloud, country_distribution


st.set_page_config(
    page_title="Customer Intelligence & Targeting Engine",
    page_icon="CI",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.8rem; }
    .hero {
        padding: 1.2rem 1.5rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #f5f7ff 0%, #f8f1ea 55%, #eef7f3 100%);
        border: 1px solid #e6e6e6;
    }
    .hero h1 { margin-bottom: 0.2rem; }
    .hero p { margin-top: 0.2rem; color: #333; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>Customer Intelligence & Targeting Engine</h1>
        <p>
            A business-facing demo that turns ecommerce transactions into segment scores,
            customer priorities, and campaign audiences you can explain in an interview.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    cfg = DataConfig(csv_path=Path("data.csv"))
    return get_data(cfg, valid_sales_only=True)


@st.cache_resource(show_spinner=False)
def get_product_bundle(df: pd.DataFrame):
    product_result = build_product_clusters(df, n_clusters=5)
    top_terms = top_terms_per_cluster(product_result.kmeans, product_result.vectorizer, top_n=10)
    cluster_names = derive_product_cluster_names(top_terms)
    return product_result, top_terms, cluster_names


@st.cache_resource(show_spinner=False)
def get_customer_bundle(df: pd.DataFrame, product_table: pd.DataFrame, cluster_names: dict[int, str]):
    customer_result = build_customer_features(df, product_table, n_customer_clusters=11)
    intel_result = build_customer_intelligence(
        customer_result.features,
        customer_result.labels,
        product_cluster_names=cluster_names,
    )
    return customer_result, intel_result


@st.cache_resource(show_spinner=False)
def get_model_results(features: pd.DataFrame, labels: pd.Series):
    return train_and_evaluate(features, labels)


def metric_cards(items: list[tuple[str, str]]):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def build_executive_summary_table() -> pd.DataFrame:
    total_customers = int(intel_result.summary["customer_count"])
    target_retain = select_targets(intel_result.table, objective="retain", top_n=25, min_score=60.0)
    target_winback = select_targets(intel_result.table, objective="win back", top_n=25, min_score=60.0)
    target_upsell = select_targets(intel_result.table, objective="upsell", top_n=25, min_score=60.0)

    rows = [
        {
            "kpi": "Customers analyzed",
            "value": total_customers,
            "why_it_matters": "Full customer base covered by the engine.",
        },
        {
            "kpi": "VIP customers",
            "value": int(intel_result.summary["vip_count"]),
            "why_it_matters": "High-value customers to retain and protect.",
        },
        {
            "kpi": "At-risk customers",
            "value": int(intel_result.summary["at_risk_count"]),
            "why_it_matters": "Immediate win-back and churn-prevention audience.",
        },
        {
            "kpi": "High-potential customers",
            "value": int(intel_result.summary["high_potential_count"]),
            "why_it_matters": "Best segment for upsell and cross-sell growth.",
        },
        {
            "kpi": "Average opportunity score",
            "value": float(intel_result.summary["avg_opportunity"]),
            "why_it_matters": "Overall level of marketing lift available.",
        },
        {
            "kpi": "Best model",
            "value": model_results.best_model_name,
            "why_it_matters": "Best classifier for segment prediction in this demo.",
        },
        {
            "kpi": "Retain audience size",
            "value": len(target_retain),
            "why_it_matters": "Ready-made audience for loyalty and retention campaigns.",
        },
        {
            "kpi": "Win-back audience size",
            "value": len(target_winback),
            "why_it_matters": "Ready-made audience for churn recovery campaigns.",
        },
        {
            "kpi": "Upsell audience size",
            "value": len(target_upsell),
            "why_it_matters": "Ready-made audience for basket-growth campaigns.",
        },
    ]
    return pd.DataFrame(rows)


def customer_profile_export(profile: pd.Series) -> pd.DataFrame:
    export_keys = [
        "segment",
        "lifecycle_stage",
        "recommended_action",
        "total_spend",
        "num_transactions",
        "num_products",
        "avg_basket",
        "recency_days",
        "value_score",
        "frequency_score",
        "freshness_score",
        "breadth_score",
        "engagement_score",
        "opportunity_score",
        "retention_priority",
        "upsell_priority",
        "recovery_priority",
        "top_category_name",
    ]
    return profile[export_keys].to_frame("value").reset_index(names="metric")


def show_customer_profile(profile: pd.Series):
    left, right = st.columns([1, 1])

    with left:
        metric_cards(
            [
                ("Stage", str(profile["lifecycle_stage"])),
                ("Opportunity", f"{profile['opportunity_score']:.1f}"),
                ("Retention", f"{profile['retention_priority']:.1f}"),
                ("Upsell", f"{profile['upsell_priority']:.1f}"),
            ]
        )
        st.dataframe(
            profile[
                [
                    "segment",
                    "total_spend",
                    "num_transactions",
                    "num_products",
                    "avg_basket",
                    "recency_days",
                    "value_score",
                    "frequency_score",
                    "freshness_score",
                    "breadth_score",
                    "top_category_name",
                    "recommended_action",
                ]
            ].to_frame("value"),
            use_container_width=True,
        )

    with right:
        score_frame = pd.DataFrame(
            {
                "score": [
                    profile["value_score"],
                    profile["frequency_score"],
                    profile["freshness_score"],
                    profile["breadth_score"],
                    profile["opportunity_score"],
                ]
            },
            index=["Value", "Frequency", "Freshness", "Breadth", "Opportunity"],
        ).reset_index(names="dimension")
        fig = px.bar(score_frame, x="dimension", y="score", range_y=[0, 100])
        fig.update_traces(marker_color="#4c78a8")
        st.plotly_chart(fig, use_container_width=True)


df = load_data()
summary = dataset_summary(df)
product_result, top_terms, cluster_names = get_product_bundle(df)
customer_result, intel_result = get_customer_bundle(df, product_result.product_table, cluster_names)
model_results = get_model_results(customer_result.features, customer_result.labels)
executive_summary = build_executive_summary_table()

tabs = st.tabs(
    [
        "Executive Overview",
        "Dataset Explorer",
        "Product Intelligence",
        "Customer Segmentation",
        "Targeting Engine",
        "Model Lab",
        "Prediction",
    ]
)


with tabs[0]:
    st.subheader("What this engine does")
    st.write(
        textwrap.dedent(
            """
            This version is built for decision-making, not just analysis.
            It answers four business questions:
            who are our best customers, who is at risk, who is ready for upsell,
            and what action should marketing take next?
            """
        )
    )

    metric_cards(
        [
            ("Rows", f"{summary['rows']:,}"),
            ("Customers", f"{summary['unique_customers']:,}"),
            ("Products", f"{summary['unique_products']:,}"),
            ("Invoices", f"{summary['unique_invoices']:,}"),
            ("Countries", f"{summary['countries']:,}"),
        ]
    )

    c1, c2, c3 = st.columns(3)
    c1.info("Explainable scoring", icon=":material/check_circle:")
    c2.info("Target lists by objective", icon=":material/target:")
    c3.info("Campaign actions per customer", icon=":material/campaign:")

    st.write(
        """
        **Interview talking point**
        - Product descriptions are grouped into customer-friendly categories.
        - Customers are scored using recency, frequency, value, and category breadth.
        - The system then assigns lifecycle stages and suggests a marketing action.
        """
    )

    st.markdown("### Executive summary")
    summary_metrics = [
        ("Customers analyzed", f"{intel_result.summary['customer_count']:,}"),
        ("VIP customers", f"{intel_result.summary['vip_count']:,}"),
        ("At-risk customers", f"{intel_result.summary['at_risk_count']:,}"),
        ("High-potential customers", f"{intel_result.summary['high_potential_count']:,}"),
        ("Average opportunity", f"{intel_result.summary['avg_opportunity']:.1f}"),
    ]
    metric_cards(summary_metrics)

    st.dataframe(executive_summary, use_container_width=True)
    st.download_button(
        "Download executive summary",
        data=executive_summary.to_csv(index=False).encode("utf-8"),
        file_name="executive_summary.csv",
        mime="text/csv",
    )


with tabs[1]:
    st.subheader("Dataset Explorer")

    metric_cards(
        [
            ("Missing CustomerID", str(int(df["CustomerID"].isna().sum()))),
            ("Duplicates", str(int(df.duplicated().sum()))),
            ("Date Range", f"{df['InvoiceDate'].min().date()} to {df['InvoiceDate'].max().date()}"),
        ]
    )

    st.dataframe(df.head(50), use_container_width=True)

    st.write("Missing values")
    missing = df.isna().sum().to_frame("missing").sort_values("missing", ascending=False)
    st.dataframe(missing, use_container_width=True)

    st.write("Orders by country")
    country_df = country_distribution(df)
    st.plotly_chart(px.bar(country_df, x="Country", y="Orders"), use_container_width=True)


with tabs[2]:
    st.subheader("Product Intelligence")

    st.write("Top keywords per product cluster")
    terms_rows = [
        {"cluster_id": cluster_id, "cluster_name": cluster_names[cluster_id], "top_terms": ", ".join(terms)}
        for cluster_id, terms in top_terms.items()
    ]
    st.dataframe(pd.DataFrame(terms_rows), use_container_width=True)

    st.write("Product category volume")
    products = product_result.product_table
    counts = products["product_cluster"].value_counts().rename_axis("cluster_id").reset_index(name="products")
    counts["cluster_name"] = counts["cluster_id"].map(cluster_names)
    st.plotly_chart(px.bar(counts, x="cluster_name", y="products"), use_container_width=True)

    st.write("Word cloud")
    wc = build_wordcloud(products["Description"])
    st.image(wc.to_array(), use_container_width=True)


with tabs[3]:
    st.subheader("Customer Segmentation")

    feature_table = customer_result.features.copy()
    feature_table["segment"] = customer_result.labels

    metric_cards(
        [
            ("Segments", str(int(customer_result.labels.nunique()))),
            ("Highest Stage", intel_result.summary["top_stage"]),
            ("Average Opportunity", f"{intel_result.summary['avg_opportunity']:.1f}"),
            ("VIPs", str(intel_result.summary["vip_count"])),
            ("At Risk", str(intel_result.summary["at_risk_count"])),
        ]
    )

    st.dataframe(feature_table.head(50), use_container_width=True)

    pca = PCA(n_components=2, random_state=42)
    X_scaled = StandardScaler().fit_transform(customer_result.features)
    proj = pca.fit_transform(X_scaled)
    proj_df = pd.DataFrame(
        {
            "pc1": proj[:, 0],
            "pc2": proj[:, 1],
            "segment": customer_result.labels.values,
        }
    )
    st.plotly_chart(px.scatter(proj_df, x="pc1", y="pc2", color="segment", opacity=0.7), use_container_width=True)


with tabs[4]:
    st.subheader("Customer Targeting Engine")
    st.write(
        """
        This is the part you can present as the actual business engine.
        It converts customer data into an action list for marketing, lifecycle,
        and retention teams.
        """
    )

    metric_cards(
        [
            ("VIP", str(intel_result.summary["vip_count"])),
            ("Loyal", str(intel_result.summary["loyal_count"])),
            ("High Potential", str(intel_result.summary["high_potential_count"])),
            ("At Risk", str(intel_result.summary["at_risk_count"])),
            ("Avg Priority", f"{intel_result.summary['avg_retention_priority']:.1f}"),
        ]
    )

    stage_counts = intel_result.stage_counts.copy()
    st.plotly_chart(
        px.bar(stage_counts, x="lifecycle_stage", y="customers", title="Lifecycle stage distribution"),
        use_container_width=True,
    )

    score_scatter = intel_result.table.reset_index()[["CustomerID", "freshness_score", "value_score", "lifecycle_stage", "opportunity_score"]]
    st.plotly_chart(
        px.scatter(
            score_scatter,
            x="freshness_score",
            y="value_score",
            color="lifecycle_stage",
            size="opportunity_score",
            hover_data=["CustomerID"],
            title="Value vs freshness",
        ),
        use_container_width=True,
    )

    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        objective = st.selectbox(
            "Campaign objective",
            ["retain", "win back", "upsell", "cross sell", "high value", "vip", "activation"],
            index=0,
            help="Choose the business outcome you want the audience to support.",
        )
    with c2:
        min_score = st.slider("Minimum score", 0.0, 100.0, 60.0, 1.0)
    with c3:
        top_n = st.slider("Audience size", 10, 200, 50, 10)

    targets = select_targets(
        intel_result.table,
        objective=objective,
        top_n=top_n,
        min_score=min_score,
    )

    if not targets.empty:
        t1, t2, t3 = st.columns(3)
        t1.metric("Customers targeted", f"{len(targets):,}")
        t2.metric("Avg opportunity", f"{targets['opportunity_score'].mean():.1f}")
        t3.metric("Avg spend", f"{targets['total_spend'].mean():.2f}")

        st.dataframe(
            targets[
                [
                    "lifecycle_stage",
                    "opportunity_score",
                    "retention_priority",
                    "upsell_priority",
                    "recovery_priority",
                    "total_spend",
                    "num_transactions",
                    "recency_days",
                    "top_category_name",
                    "recommended_action",
                ]
            ],
            use_container_width=True,
        )

        csv_data = targets.reset_index().to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download target list",
            data=csv_data,
            file_name=f"{objective.replace(' ', '_')}_target_list.csv",
            mime="text/csv",
        )
    else:
        st.warning("No customers matched the current filters.")

    lookup_id = st.text_input("CustomerID lookup")
    if lookup_id:
        profile = get_customer_profile(intel_result.table, lookup_id)
        if profile is None:
            st.error("CustomerID not found.")
        else:
            st.markdown("### Customer profile")
            show_customer_profile(profile)
            profile_export = customer_profile_export(profile)
            st.download_button(
                "Download customer profile",
                data=profile_export.to_csv(index=False).encode("utf-8"),
                file_name=f"customer_{lookup_id}_profile.csv",
                mime="text/csv",
            )


with tabs[5]:
    st.subheader("Model Lab")
    st.write("A compact classifier benchmark for predicting the customer segment.")
    st.dataframe(model_results.metrics, use_container_width=True)

    best_name = model_results.best_model_name
    st.write(f"Best model: {best_name}")

    cm = pd.DataFrame(model_results.confusion[best_name])
    st.plotly_chart(px.imshow(cm, text_auto=True, aspect="auto"), use_container_width=True)


with tabs[6]:
    st.subheader("Prediction")
    st.write("Enter basket behavior to predict the customer segment.")

    with st.form("predict_form"):
        c1, c2, c3, c4 = st.columns(4)
        avg_basket = c1.number_input("Average basket value", min_value=0.0, value=120.0, step=5.0)
        num_transactions = c2.number_input("Transactions", min_value=1, value=3, step=1)
        num_products = c3.number_input("Unique products", min_value=1, value=8, step=1)
        recency_days = c4.number_input("Days since last purchase", min_value=0, value=30, step=1)

        st.write("Category spend share")
        shares = []
        share_cols = st.columns(5)
        for i in range(5):
            shares.append(share_cols[i].number_input(f"Category {i}", min_value=0.0, value=20.0, step=5.0))

        submitted = st.form_submit_button("Predict segment")

    if submitted:
        vec = make_feature_vector(
            avg_basket=avg_basket,
            num_transactions=int(num_transactions),
            num_products=int(num_products),
            recency_days=int(recency_days),
            category_shares=shares,
        )
        vec = vec.reindex(columns=customer_result.features.columns, fill_value=0)
        best_model = model_results.models[model_results.best_model_name]
        pred = best_model.predict(vec)[0]
        st.success(f"Predicted customer segment: {pred}")
