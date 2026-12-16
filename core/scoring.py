"""Model training and applicant scoring utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

from .data import FEATURES, validate_applicant

MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


def train_models(data: pd.DataFrame, random_state: int = 42) -> dict:
    """Train three classifiers and return holdout metrics and diagnostics."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty pandas DataFrame")
    missing = [column for column in FEATURES + ["repaid"] if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(missing)}")
    if data["repaid"].nunique() != 2:
        raise ValueError("Target column 'repaid' must contain both classes")

    x = data[FEATURES].astype(float)
    y = data["repaid"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=random_state, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline(
            [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1500, class_weight="balanced"))]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=9, min_samples_leaf=4,
            class_weight="balanced_subsample", random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.08, l2_regularization=1.0,
            random_state=random_state
        ),
    }

    metrics: dict[str, dict] = {}
    importances: dict[str, pd.DataFrame] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        }
        permutation = permutation_importance(
            model, x_test, y_test, n_repeats=3, random_state=random_state,
            scoring="roc_auc", n_jobs=-1
        )
        frame = pd.DataFrame(
            {"feature": FEATURES, "importance": np.maximum(permutation.importances_mean, 0)}
        ).sort_values("importance", ascending=False, ignore_index=True)
        total = frame["importance"].sum()
        if total > 0:
            frame["importance"] = frame["importance"] / total
        importances[name] = frame

    return {
        "models": models,
        "metrics": metrics,
        "feature_importance": importances,
        "X_test": x_test,
        "y_test": y_test,
        "sample_count": int(len(data)),
    }


def score_applicant(applicant: dict, model_name: str, trained: dict) -> dict:
    """Return the modelled probability of simulated repayment for one applicant."""
    if model_name not in trained.get("models", {}):
        raise ValueError(f"Unknown model: {model_name}")
    normalized = validate_applicant(applicant)
    row = pd.DataFrame([normalized], columns=FEATURES)
    probability = float(trained["models"][model_name].predict_proba(row)[0, 1])
    probability = min(max(probability, 0.0), 1.0)
    if probability >= 0.70:
        band = "Lower simulated risk"
    elif probability >= 0.45:
        band = "Moderate simulated risk"
    else:
        band = "Higher simulated risk"
    return {
        "repayment_probability": probability,
        "risk_band": band,
        "model": model_name,
        "features": normalized,
    }
