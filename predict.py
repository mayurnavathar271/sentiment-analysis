"""Predict the sentiment of a review from the command line."""

from __future__ import annotations

import argparse
import json

from src.model_pipeline import BEST_MODEL_PATH, VECTORIZER_PATH, load_artifacts, predict_sentiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict sentiment for a review")
    parser.add_argument("review", nargs="?", default=None, help="Review text to analyze")
    parser.add_argument("--model-path", type=str, default=str(BEST_MODEL_PATH), help="Path to the trained model")
    parser.add_argument("--vectorizer-path", type=str, default=str(VECTORIZER_PATH), help="Path to the TF-IDF vectorizer")
    args = parser.parse_args()

    review_text = args.review
    if review_text is None:
        review_text = input("Enter a movie review: ").strip()

    model, vectorizer = load_artifacts(args.model_path, args.vectorizer_path)
    prediction, confidence = predict_sentiment(review_text, model, vectorizer)

    output = {
        "sentiment": prediction,
        "confidence": round(confidence, 4),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
