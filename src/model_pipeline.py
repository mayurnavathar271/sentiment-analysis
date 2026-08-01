"""Reusable training and inference pipeline for sentiment analysis."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.data_utils import load_dataset
from src.text_preprocessing import preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"


def load_cleaned_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the dataset and create a cleaned review column."""
    df = load_dataset(path)
    df = (
        df.dropna(subset=["review", "sentiment"])
        .drop_duplicates(subset=["review"])
        .reset_index(drop=True)
    )

    df["clean_review"] = df["review"].astype(str).apply(preprocess_text)
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df = df[df["sentiment"].isin(["positive", "negative"])].copy()
    df["sentiment"] = df["sentiment"].map(
        {"negative": "negative", "positive": "positive"}
    )
    return df


def prepare_training_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, TfidfVectorizer]:
    """Create the train/test split and fit the TF-IDF vectorizer."""
    X = df["clean_review"].fillna("").astype(str)
    y = df["sentiment"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        max_features=20000,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer


def build_models() -> List[Tuple[str, Any]]:
    """Return the list of models to evaluate."""
    return [
        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=4000,
                solver="liblinear",
                C=2.0,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        ("Naive Bayes", MultinomialNB(alpha=0.1)),
        (
            "Support Vector Machine",
            LinearSVC(C=1.5, class_weight="balanced"),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]


def evaluate_models(
    X_train_tfidf: np.ndarray,
    X_test_tfidf: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> List[Dict[str, Any]]:
    """Train each model, evaluate metrics, and return the results."""
    results: List[Dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, model in build_models():
            model.fit(X_train_tfidf, y_train)
            predictions = model.predict(X_test_tfidf)

            results.append(
                {
                    "name": name,
                    "model": model,
                    "accuracy": accuracy_score(y_test, predictions),
                    "precision": precision_score(
                        y_test,
                        predictions,
                        pos_label="positive",
                        zero_division=0,
                    ),
                    "recall": recall_score(
                        y_test,
                        predictions,
                        pos_label="positive",
                        zero_division=0,
                    ),
                    "f1": f1_score(
                        y_test,
                        predictions,
                        pos_label="positive",
                        zero_division=0,
                    ),
                    "classification_report": classification_report(
                        y_test,
                        predictions,
                        output_dict=True,
                    ),
                    "confusion_matrix": confusion_matrix(
                        y_test,
                        predictions,
                        labels=["negative", "positive"],
                    ),
                }
            )

    return results


def select_best_model(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Choose the model with the highest accuracy."""
    return max(results, key=lambda result: result["accuracy"])


def save_artifacts(
    model: Any,
    vectorizer: Any,
    model_path: str | Path = BEST_MODEL_PATH,
    vectorizer_path: str | Path = VECTORIZER_PATH,
) -> Tuple[Path, Path]:
    """Save the best model and TF-IDF vectorizer to disk."""
    model_path = Path(model_path)
    vectorizer_path = Path(vectorizer_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    return model_path, vectorizer_path


def load_artifacts(
    model_path: str | Path = BEST_MODEL_PATH,
    vectorizer_path: str | Path = VECTORIZER_PATH,
) -> Tuple[Any, Any]:
    """Load the saved model and vectorizer from disk."""
    model = joblib.load(Path(model_path))
    vectorizer = joblib.load(Path(vectorizer_path))
    return model, vectorizer


def predict_sentiment(review: str, model: Any, vectorizer: Any) -> Tuple[str, float]:
    """Predict sentiment for a single review and return the label with confidence."""
    cleaned_review = preprocess_text(review)
    features = vectorizer.transform([cleaned_review])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_label = str(model.classes_[predicted_index])
        confidence = float(probabilities[predicted_index])
        return predicted_label, confidence

    decision_scores = model.decision_function(features)[0]
    positive_probability = 1 / (1 + np.exp(-decision_scores))
    classes = list(model.classes_)
    if classes[0] == "negative" and classes[1] == "positive":
        probabilities = np.array([1 - positive_probability, positive_probability])
    else:
        probabilities = np.array([positive_probability, 1 - positive_probability])

    predicted_index = int(np.argmax(probabilities))
    predicted_label = str(classes[predicted_index])
    confidence = float(probabilities[predicted_index])
    return predicted_label, confidence
