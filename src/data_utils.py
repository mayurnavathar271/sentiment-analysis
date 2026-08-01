"""Utilities for loading and preparing the movie review dataset."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd

try:
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.tokenize import word_tokenize
except Exception:  # pragma: no cover - optional dependency
    nltk_stopwords = None
    word_tokenize = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "IMDB Dataset.csv"
DEFAULT_DATA_CANDIDATES = [
    DATA_DIR / "IMDB Dataset.csv",
    DATA_DIR / "IMDB_Dataset.csv",
    DATA_DIR / "imdb_reviews.csv",
    DATA_DIR / "dataset.csv",
]

POSITIVE_LABELS = {"positive", "pos", "1", "true", "yes"}
NEGATIVE_LABELS = {"negative", "neg", "0", "false", "no"}

FALLBACK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "our",
    "the",
    "this",
    "to",
    "was",
    "were",
    "with",
    "movie",
    "film",
    "films",
    "very",
}


def _build_sample_dataset() -> pd.DataFrame:
    """Create a compact sample dataset if no CSV is available."""
    reviews = [
        ("A fantastic and thrilling movie with great performances.", "positive"),
        ("The plot was boring and the acting felt flat.", "negative"),
        ("Excellent direction and a very compelling story.", "positive"),
        ("I hated the ending and the characters were uninteresting.", "negative"),
        ("This film is entertaining, funny, and visually stunning.", "positive"),
        ("The pacing was slow and the dialogue was weak.", "negative"),
        ("An emotional masterpiece that kept me engaged throughout.", "positive"),
        ("A disappointing experience with poor writing and bad pacing.", "negative"),
        ("Loved the soundtrack and the memorable scenes.", "positive"),
        ("Terrible script and awkward performances made it painful to watch.", "negative"),
        ("A smart and witty comedy that made me laugh a lot.", "positive"),
        ("The movie felt repetitive and lacked originality.", "negative"),
        ("Great cinematography and a powerful message.", "positive"),
        ("I would not recommend this movie to anyone.", "negative"),
        ("The characters felt real and the story was moving.", "positive"),
        ("It was a mess from start to finish.", "negative"),
    ]
    return pd.DataFrame(reviews, columns=["review", "sentiment"])


def _normalize_sentiment(value: object) -> str:
    """Convert common sentiment labels to positive/negative."""
    if value is None:
        return "negative"
    label = str(value).strip().lower()
    if label in POSITIVE_LABELS:
        return "positive"
    if label in NEGATIVE_LABELS:
        return "negative"
    return label


def _get_stop_words() -> set[str]:
    """Return a stop-word set using NLTK when available."""
    if nltk_stopwords is not None:
        try:
            return set(nltk_stopwords.words("english"))
        except Exception:  # pragma: no cover - download may fail
            return FALLBACK_STOPWORDS
    return FALLBACK_STOPWORDS


STOP_WORDS = _get_stop_words()


def preprocess_text(text: str) -> str:
    """Clean a review by lowercasing, stripping punctuation, and removing stop words."""
    if not isinstance(text, str):
        return ""

    cleaned = text.lower()
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if word_tokenize is not None:
        try:
            tokens = word_tokenize(cleaned)
        except Exception:  # pragma: no cover - tokenization fallback
            tokens = re.findall(r"[a-z]+", cleaned)
    else:
        tokens = re.findall(r"[a-z]+", cleaned)

    filtered_tokens = [token for token in tokens if token not in STOP_WORDS and len(token) > 2]
    return " ".join(filtered_tokens)


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the dataset from CSV, or build a sample dataset if the file is missing."""
    if path is not None:
        dataset_path = Path(path).resolve()
    else:
        dataset_path = next(
            (candidate.resolve() for candidate in DEFAULT_DATA_CANDIDATES if candidate.exists()),
            DATA_PATH.resolve(),
        )

    if not dataset_path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        sample_df = _build_sample_dataset()
        sample_df.to_csv(dataset_path, index=False)
        df = sample_df
    else:
        df = pd.read_csv(dataset_path)

    required_columns = {"review", "sentiment"}
    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset must contain 'review' and 'sentiment' columns.")

    df = df.copy()
    df["review"] = df["review"].fillna("")
    df["sentiment"] = df["sentiment"].apply(_normalize_sentiment)
    df["clean_review"] = df["review"].apply(preprocess_text)
    return df
