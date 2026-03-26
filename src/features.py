from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


_NON_ALPHA = re.compile(r"[^a-zA-Z ]+")


def _clean_text(s: str) -> str:
    s = s.lower()
    s = _NON_ALPHA.sub(" ", s)
    s = " ".join(w for w in s.split() if len(w) >= 3)
    return s


@dataclass(frozen=True)
class ProductClusterResult:
    kmeans: KMeans
    vectorizer: TfidfVectorizer
    product_table: pd.DataFrame  # columns: StockCode, Description, product_cluster


def build_product_clusters(
    df: pd.DataFrame,
    n_clusters: int = 5,
    max_features: int = 1000,
    random_state: int = 42,
) -> ProductClusterResult:
    products = (
        df[["StockCode", "Description"]]
        .dropna()
        .groupby("StockCode", as_index=False)
        .agg(Description=("Description", "first"))
        .copy()
    )
    products["clean_desc"] = products["Description"].astype(str).map(_clean_text)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
    )
    X = vectorizer.fit_transform(products["clean_desc"])

    kmeans = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    labels = kmeans.fit_predict(X)
    products["product_cluster"] = labels

    return ProductClusterResult(kmeans=kmeans, vectorizer=vectorizer, product_table=products)


def top_terms_per_cluster(
    kmeans: KMeans, vectorizer: TfidfVectorizer, top_n: int = 10
) -> dict[int, list[str]]:
    terms = vectorizer.get_feature_names_out()
    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
    result: dict[int, list[str]] = {}
    for i in range(kmeans.n_clusters):
        top = [terms[ind] for ind in order_centroids[i, :top_n]]
        result[i] = top
    return result


@dataclass(frozen=True)
class CustomerFeaturesResult:
    features: pd.DataFrame  # indexed by CustomerID
    labels: pd.Series  # cluster labels aligned to features
    scaler: StandardScaler
    kmeans: KMeans


def build_customer_features(
    df: pd.DataFrame,
    product_clusters: pd.DataFrame,
    n_customer_clusters: int = 11,
    random_state: int = 42,
) -> CustomerFeaturesResult:
    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # attach product cluster
    df = df.merge(
        product_clusters[["StockCode", "product_cluster"]],
        on="StockCode",
        how="left",
    )

    # per-customer basics
    agg = df.groupby("CustomerID").agg(
        total_spend=("TotalPrice", "sum"),
        num_transactions=("InvoiceNo", "nunique"),
        num_products=("StockCode", "nunique"),
        avg_basket=("TotalPrice", "mean"),
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
    )
    max_date = df["InvoiceDate"].max()
    agg["recency_days"] = (max_date - agg["last_purchase"]).dt.days
    agg = agg.drop(columns=["first_purchase", "last_purchase"])

    # category spend shares
    cat_spend = (
        df.groupby(["CustomerID", "product_cluster"])["TotalPrice"]
        .sum()
        .unstack(fill_value=0)
    )
    # ensure consistent columns
    for c in range(product_clusters["product_cluster"].nunique()):
        if c not in cat_spend.columns:
            cat_spend[c] = 0.0
    cat_spend = cat_spend.sort_index(axis=1)
    cat_share = cat_spend.div(cat_spend.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    cat_share.columns = [f"cat_share_{c}" for c in cat_share.columns]

    features = agg.join(cat_share, how="left").fillna(0)

    # clustering
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    kmeans = KMeans(n_clusters=n_customer_clusters, n_init="auto", random_state=random_state)
    labels = pd.Series(kmeans.fit_predict(X), index=features.index, name="segment")

    return CustomerFeaturesResult(features=features, labels=labels, scaler=scaler, kmeans=kmeans)


def make_feature_vector(
    *,
    avg_basket: float,
    num_transactions: int,
    num_products: int,
    recency_days: int,
    category_shares: Iterable[float],
) -> pd.DataFrame:
    shares = list(category_shares)
    total = sum(shares)
    if total <= 0:
        shares = [0.0 for _ in shares]
    else:
        shares = [v / total for v in shares]

    data = {
        "total_spend": max(avg_basket * max(num_transactions, 1), 0.0),
        "num_transactions": max(num_transactions, 1),
        "num_products": max(num_products, 1),
        "avg_basket": max(avg_basket, 0.0),
        "recency_days": max(recency_days, 0),
    }
    for i, v in enumerate(shares):
        data[f"cat_share_{i}"] = v
    return pd.DataFrame([data])
