from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


def _pct_score(series: pd.Series, *, ascending: bool = True) -> pd.Series:
    ranks = series.rank(method="average", pct=True, ascending=ascending)
    return (ranks * 100).clip(0, 100)


def _normalized_entropy(frame: pd.DataFrame) -> pd.Series:
    values = frame.clip(lower=0).astype(float)
    row_sum = values.sum(axis=1).replace(0, np.nan)
    normalized = values.div(row_sum, axis=0).fillna(0)
    entropy = -(normalized * np.log(normalized + 1e-12)).sum(axis=1)
    max_entropy = np.log(max(len(values.columns), 2))
    return (entropy / max_entropy).fillna(0).clip(0, 1)


def _make_cluster_name(terms: Iterable[str], cluster_id: int) -> str:
    tokens: list[str] = []
    for term in terms:
        for token in str(term).split():
            token = token.strip()
            if len(token) <= 2 or token in tokens:
                continue
            tokens.append(token)
            if len(tokens) >= 2:
                break
        if len(tokens) >= 2:
            break

    if not tokens:
        return f"Category {cluster_id}"
    return " ".join(token.title() for token in tokens)


def derive_product_cluster_names(top_terms: dict[int, list[str]]) -> dict[int, str]:
    return {cluster_id: _make_cluster_name(terms, cluster_id) for cluster_id, terms in top_terms.items()}


@dataclass(frozen=True)
class CustomerIntelligenceResult:
    table: pd.DataFrame
    summary: dict[str, float | int | str]
    stage_counts: pd.DataFrame


def _recommend_action(stage: str, top_category_name: str) -> str:
    if stage == "VIP":
        return f"Invite to loyalty perks and early access offers in {top_category_name}."
    if stage == "Loyal":
        return f"Reward repeat buying and suggest bundles around {top_category_name}."
    if stage == "High Potential":
        return f"Upsell a premium bundle and increase basket size with {top_category_name}."
    if stage == "Cross-sell Ready":
        return f"Recommend complementary products alongside {top_category_name}."
    if stage == "Category Specialist":
        return f"Expand from {top_category_name} into adjacent categories."
    if stage == "At Risk":
        return "Send a win-back offer before the customer goes dormant."
    if stage == "New Customer":
        return "Trigger a second-purchase incentive and onboarding message."
    if stage == "Low Engagement":
        return "Use a low-friction activation campaign with a simple offer."
    return "Keep the customer engaged with a relevant, low-friction recommendation."


def build_customer_intelligence(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    product_cluster_names: dict[int, str] | None = None,
) -> CustomerIntelligenceResult:
    table = features.copy()
    table.index.name = "CustomerID"
    table["segment"] = labels.reindex(table.index).astype(int)

    share_cols = [c for c in table.columns if c.startswith("cat_share_")]
    if share_cols:
        shares = table[share_cols].fillna(0)
        table["top_category_id"] = shares.idxmax(axis=1).str.replace("cat_share_", "", regex=False).astype(int)
        table["top_category_share"] = shares.max(axis=1)
        table["category_entropy"] = _normalized_entropy(shares)
        table["category_breadth"] = (1 - table["top_category_share"]).clip(0, 1)
    else:
        table["top_category_id"] = 0
        table["top_category_share"] = 0.0
        table["category_entropy"] = 0.0
        table["category_breadth"] = 0.0

    table["value_score"] = (
        0.7 * _pct_score(table["total_spend"]) + 0.3 * _pct_score(table["avg_basket"])
    ).clip(0, 100)
    table["frequency_score"] = _pct_score(table["num_transactions"])
    table["freshness_score"] = _pct_score(table["recency_days"], ascending=False)
    table["diversity_score"] = _pct_score(table["num_products"])
    table["breadth_score"] = _pct_score(table["category_breadth"])
    table["engagement_score"] = (
        0.55 * table["frequency_score"] + 0.45 * table["freshness_score"]
    ).clip(0, 100)
    table["opportunity_score"] = (
        0.35 * table["value_score"]
        + 0.35 * table["engagement_score"]
        + 0.20 * table["breadth_score"]
        + 0.10 * table["diversity_score"]
    ).clip(0, 100)
    table["retention_priority"] = (
        0.60 * table["value_score"]
        + 0.40 * (100 - table["freshness_score"])
    ).clip(0, 100)
    table["upsell_priority"] = (
        0.45 * table["opportunity_score"]
        + 0.35 * table["breadth_score"]
        + 0.20 * table["value_score"]
    ).clip(0, 100)
    table["recovery_priority"] = (
        0.55 * table["value_score"]
        + 0.45 * (100 - table["freshness_score"])
    ).clip(0, 100)

    if product_cluster_names:
        table["top_category_name"] = table["top_category_id"].map(product_cluster_names).fillna(
            table["top_category_id"].map(lambda x: f"Category {x}")
        )
    else:
        table["top_category_name"] = table["top_category_id"].map(lambda x: f"Category {x}")

    concentration = table["top_category_share"]
    value = table["value_score"]
    frequency = table["frequency_score"]
    freshness = table["freshness_score"]
    breadth = table["breadth_score"]

    n_transactions = table["num_transactions"].fillna(0)
    engagement_score = table["engagement_score"]

    conditions = [
        (n_transactions <= 1),
        (value >= 80) & (frequency >= 70) & (freshness >= 60),
        (freshness <= 35) & ((value >= 60) | (frequency >= 60)),
        (frequency >= 70) & (freshness >= 55),
        (breadth >= 70) & (frequency >= 45),
        (concentration >= 0.65) & (frequency >= 40),
        (value >= 65) & (freshness >= 45),
        (engagement_score >= 50),
        (value < 35) & (frequency < 35) & (freshness < 35),
    ]
    choices = [
        "New Customer",
        "VIP",
        "At Risk",
        "Loyal",
        "Cross-sell Ready",
        "Category Specialist",
        "High Potential",
        "Active",
        "Low Engagement",
    ]
    table["lifecycle_stage"] = np.select(conditions, choices, default="Low Engagement")
    table["recommended_action"] = [
        _recommend_action(stage_name, cat_name)
        for stage_name, cat_name in zip(table["lifecycle_stage"], table["top_category_name"])
    ]

    stage_counts = (
        table["lifecycle_stage"]
        .value_counts()
        .rename_axis("lifecycle_stage")
        .reset_index(name="customers")
    )

    summary = {
        "customer_count": int(len(table)),
        "vip_count": int((table["lifecycle_stage"] == "VIP").sum()),
        "loyal_count": int((table["lifecycle_stage"] == "Loyal").sum()),
        "at_risk_count": int((table["lifecycle_stage"] == "At Risk").sum()),
        "high_potential_count": int((table["lifecycle_stage"] == "High Potential").sum()),
        "avg_opportunity": round(float(table["opportunity_score"].mean()), 2),
        "avg_retention_priority": round(float(table["retention_priority"].mean()), 2),
        "top_stage": str(stage_counts.iloc[0]["lifecycle_stage"]) if not stage_counts.empty else "N/A",
    }

    return CustomerIntelligenceResult(table=table, summary=summary, stage_counts=stage_counts)


def select_targets(
    intel: pd.DataFrame,
    *,
    objective: str,
    top_n: int = 50,
    min_score: float = 0.0,
) -> pd.DataFrame:
    objective = objective.lower().strip().replace("_", " ")
    frame = intel.copy()

    if objective == "retain":
        filtered = frame[frame["lifecycle_stage"].isin(["VIP", "Loyal", "High Potential", "Active"])]
        sort_col = "retention_priority"
        ascending = False
    elif objective == "win back":
        filtered = frame[frame["lifecycle_stage"].isin(["At Risk", "Low Engagement", "Category Specialist"])]
        sort_col = "recovery_priority"
        ascending = False
    elif objective == "upsell":
        filtered = frame[frame["lifecycle_stage"].isin(["High Potential", "Cross-sell Ready", "VIP"])]
        sort_col = "upsell_priority"
        ascending = False
    elif objective == "cross sell":
        filtered = frame[frame["lifecycle_stage"].isin(["Cross-sell Ready", "Category Specialist"])]
        sort_col = "upsell_priority"
        ascending = False
    elif objective == "high value":
        filtered = frame[frame["lifecycle_stage"].isin(["VIP", "Loyal", "High Potential"])]
        sort_col = "value_score"
        ascending = False
    elif objective == "vip":
        filtered = frame[frame["lifecycle_stage"].eq("VIP")]
        sort_col = "value_score"
        ascending = False
    elif objective == "activation":
        filtered = frame[frame["lifecycle_stage"].isin(["New Customer", "Low Engagement", "Active"])]
        sort_col = "freshness_score"
        ascending = False
    else:
        filtered = frame
        sort_col = "opportunity_score"
        ascending = False

    filtered = filtered[filtered[sort_col] >= min_score]
    ordered = filtered.sort_values(by=[sort_col, "opportunity_score"], ascending=[ascending, False])
    return ordered.head(top_n).copy()


def get_customer_profile(intel: pd.DataFrame, customer_id: str) -> pd.Series | None:
    if customer_id not in intel.index:
        return None
    return intel.loc[customer_id]
