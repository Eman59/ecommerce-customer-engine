from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from wordcloud import WordCloud, STOPWORDS


def build_wordcloud(texts: Iterable[str], max_words: int = 120) -> WordCloud:
    text = " ".join(t for t in texts if isinstance(t, str))
    wc = WordCloud(
        width=900,
        height=400,
        background_color="white",
        max_words=max_words,
        stopwords=STOPWORDS,
        colormap="viridis",
    )
    wc.generate(text)
    return wc


def country_distribution(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    if "Country" not in df.columns:
        return pd.DataFrame(columns=["Country", "Orders"])
    counts = df.groupby("Country")["InvoiceNo"].nunique().sort_values(ascending=False)
    counts = counts.head(top_n).reset_index()
    counts.columns = ["Country", "Orders"]
    return counts
