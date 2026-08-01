"""Train multiple sentiment analysis models and save the best model and vectorizer."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import pandas as pd

from src.model_pipeline import (
    BEST_MODEL_PATH,
    VECTORIZER_PATH,
    evaluate_models,
    load_cleaned_dataset,
    prepare_training_data,
    save_artifacts,
    select_best_model,
)


def print_results(results: List[Dict[str, Any]]) -> None:
    """Print evaluation results for each model."""
    for result in results:
        print(f"\nModel: {result['name']}")
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall: {result['recall']:.4f}")
        print(f"F1 Score: {result['f1']:.4f}")
        print("Classification Report:")
        print(pd.DataFrame(result["classification_report"]).T)
        print("Confusion Matrix:")
        print(result["confusion_matrix"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare sentiment analysis models")
    parser.add_argument("--data", type=str, default=None, help="Path to the dataset CSV file")
    parser.add_argument("--model-path", type=str, default=str(BEST_MODEL_PATH), help="Where to save the best model")
    parser.add_argument("--vectorizer-path", type=str, default=str(VECTORIZER_PATH), help="Where to save the TF-IDF vectorizer")
    args = parser.parse_args()

    df = load_cleaned_dataset(args.data)
    X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer = prepare_training_data(df)

    results = evaluate_models(X_train_tfidf, X_test_tfidf, y_train, y_test)
    print_results(results)

    best_result = select_best_model(results)
    model_path, vectorizer_path = save_artifacts(best_result["model"], vectorizer, args.model_path, args.vectorizer_path)

    print(f"\nBest model: {best_result['name']}")
    print(f"Best accuracy: {best_result['accuracy']:.4f}")
    print(f"Saved model to: {model_path}")
    print(f"Saved vectorizer to: {vectorizer_path}")


if __name__ == "__main__":
    main()
