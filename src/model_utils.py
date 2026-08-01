"""Training, evaluation, and prediction helpers for the sentiment model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_utils import load_dataset, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.joblib"
PLOT_PATH = PROJECT_ROOT / "models" / "confusion_matrix.png"


def build_pipeline() -> Pipeline:
    """Create a scikit-learn pipeline for text classification."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=5000,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=2000, solver="liblinear")),
        ]
    )


def train_model(
    df: pd.DataFrame | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train a sentiment classifier and return the model plus metrics."""
    if df is None:
        df = load_dataset()

    X = df["clean_review"].fillna("").astype(str)
    y = df["sentiment"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)
    cm = confusion_matrix(y_test, predictions, labels=["negative", "positive"])

    metrics = {
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": cm,
        "test_size": test_size,
    }
    return pipeline, metrics


def save_model(model: Pipeline, path: str | Path | None = None) -> Path:
    """Persist the trained model to disk."""
    target_path = Path(path) if path is not None else MODEL_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target_path)
    return target_path


def load_model(path: str | Path | None = None) -> Pipeline:
    """Load a saved model from disk."""
    target_path = Path(path) if path is not None else MODEL_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Model was not found at {target_path}")
    return joblib.load(target_path)


def predict_sentiment(model: Pipeline, review: str) -> str:
    """Predict the sentiment label for a single review."""
    cleaned_review = preprocess_text(review)
    prediction = model.predict([cleaned_review])[0]
    return str(prediction)


def predict_probabilities(model: Pipeline, review: str) -> Dict[str, float]:
    """Return class probabilities for a single review."""
    cleaned_review = preprocess_text(review)
    probabilities = model.predict_proba([cleaned_review])[0]
    labels = model.classes_
    return {label: float(prob) for label, prob in zip(labels, probabilities)}


def plot_confusion_matrix(cm: np.ndarray, path: str | Path | None = None) -> Path:
    """Save a confusion matrix plot to disk."""
    target_path = Path(path) if path is not None else PLOT_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["negative", "positive"],
        yticklabels=["negative", "positive"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(target_path)
    plt.close()
    return target_path


def evaluate_and_report(model: Pipeline, df: pd.DataFrame | None = None) -> Dict[str, Any]:
    """Evaluate the trained model and return a JSON-serializable summary."""
    if df is None:
        df = load_dataset()

    X = df["clean_review"].fillna("").astype(str)
    y_true = df["sentiment"].astype(str)
    y_pred = model.predict(X)

    report = classification_report(y_true, y_pred, output_dict=True)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": report,
    }
