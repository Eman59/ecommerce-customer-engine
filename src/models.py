from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class ModelResults:
    metrics: pd.DataFrame
    models: Dict[str, Pipeline]
    confusion: Dict[str, np.ndarray]
    best_model_name: str


def _build_models() -> Dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]
        ),
        "Linear SVM": Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC())]),
        "KNN": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=7))]),
        "Random Forest": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=200, random_state=42))]
        ),
        "Gradient Boosting": Pipeline(
            [("clf", GradientBoostingClassifier(random_state=42))]
        ),
        "AdaBoost": Pipeline([("clf", AdaBoostClassifier(random_state=42))]),
    }


def train_and_evaluate(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.25, random_state: int = 42
) -> ModelResults:
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

    models = _build_models()
    rows = []
    confusion = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        rows.append({"model": name, "accuracy": acc, "f1_macro": f1})
        confusion[name] = confusion_matrix(y_test, preds)

    metrics = pd.DataFrame(rows).sort_values(by=["f1_macro", "accuracy"], ascending=False)
    best_model_name = metrics.iloc[0]["model"]
    return ModelResults(metrics=metrics, models=models, confusion=confusion, best_model_name=best_model_name)
