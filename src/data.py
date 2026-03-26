from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class DataConfig:
    csv_path: Path
    encoding: str = "ISO-8859-1"


def _resolve_data_path(path: Path) -> Path:
    if path.exists():
        return path

    candidates = [
        path.parent / "data" / path.name,
        path.with_suffix(".zip"),
        path.parent / "data.zip",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return path


def load_raw_data(cfg: DataConfig) -> pd.DataFrame:
    data_path = _resolve_data_path(cfg.csv_path)
    compression = "zip" if data_path.suffix.lower() == ".zip" else None
    df = pd.read_csv(
        data_path,
        encoding=cfg.encoding,
        dtype={"CustomerID": "string", "InvoiceNo": "string"},
        compression=compression,
    )
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    # Drop rows with missing CustomerID
    if "CustomerID" in df.columns:
        df = df[df["CustomerID"].notna()]

    # Remove exact duplicates
    df = df.drop_duplicates()

    return df


def filter_valid_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Keep positive quantity and price to avoid canceled/returns in spend-based analysis."""
    df = df.copy()
    if "Quantity" in df.columns:
        df = df[df["Quantity"] > 0]
    if "UnitPrice" in df.columns:
        df = df[df["UnitPrice"] > 0]
    return df


def get_data(cfg: DataConfig, *, valid_sales_only: bool = True) -> pd.DataFrame:
    df = load_raw_data(cfg)
    df = clean_data(df)
    if valid_sales_only:
        df = filter_valid_sales(df)
    return df


def dataset_summary(df: pd.DataFrame) -> dict[str, Optional[int]]:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "unique_customers": int(df["CustomerID"].nunique()) if "CustomerID" in df.columns else None,
        "unique_products": int(df["StockCode"].nunique()) if "StockCode" in df.columns else None,
        "unique_invoices": int(df["InvoiceNo"].nunique()) if "InvoiceNo" in df.columns else None,
        "countries": int(df["Country"].nunique()) if "Country" in df.columns else None,
    }
