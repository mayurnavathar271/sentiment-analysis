"""Reusable text preprocessing utilities for NLP tasks.

This module provides production-quality helper functions for cleaning and
normalizing text before model training or analysis.
"""

from __future__ import annotations

import re
from typing import List

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
URL_PATTERN = re.compile(r"http\S+|www\.\S+")
NON_WORD_PATTERN = re.compile(r"[^a-z\s]")
TOKEN_PATTERN = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")

try:
    import spacy
except ImportError:  # pragma: no cover - optional dependency
    spacy = None

try:
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
except ImportError:  # pragma: no cover - optional dependency
    stopwords = None
    word_tokenize = None


try:
    if spacy is not None:
        nlp = spacy.load("en_core_web_sm")
    else:
        nlp = None
except OSError:
    # spaCy model is not installed. This keeps the module importable and
    # allows the caller to fall back to a simpler preprocessing path.
    nlp = None


if stopwords is not None:
    try:
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError:  # pragma: no cover - NLTK data missing
        STOP_WORDS = {
            "i",
            "me",
            "my",
            "myself",
            "we",
            "our",
            "ours",
            "ourselves",
            "you",
            "your",
            "yours",
            "yourself",
            "yourselves",
            "he",
            "him",
            "his",
            "himself",
            "she",
            "her",
            "hers",
            "herself",
            "it",
            "its",
            "itself",
            "they",
            "them",
            "their",
            "theirs",
            "themselves",
            "what",
            "which",
            "who",
            "whom",
            "this",
            "that",
            "these",
            "those",
            "am",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "having",
            "do",
            "does",
            "did",
            "doing",
            "a",
            "an",
            "the",
            "and",
            "but",
            "if",
            "or",
            "because",
            "as",
            "until",
            "while",
            "of",
            "at",
            "by",
            "for",
            "with",
            "about",
            "against",
            "between",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "to",
            "from",
            "up",
            "down",
            "in",
            "out",
            "on",
            "off",
            "over",
            "under",
            "again",
            "further",
            "then",
            "once",
            "here",
            "there",
            "when",
            "where",
            "why",
            "how",
            "all",
            "any",
            "both",
            "each",
            "few",
            "more",
            "most",
            "other",
            "some",
            "such",
            "no",
            "nor",
            "not",
            "only",
            "own",
            "same",
            "so",
            "than",
            "too",
            "very",
            "s",
            "t",
            "can",
            "will",
            "just",
            "don",
            "should",
            "now",
        }
else:
    STOP_WORDS = set()


def lowercase_text(text: str) -> str:
    """Convert text to lowercase."""
    if not isinstance(text, str):
        return ""
    return text.lower()


def remove_html_tags(text: str) -> str:
    """Remove HTML tags from text."""
    if not isinstance(text, str):
        return ""
    return HTML_TAG_PATTERN.sub(" ", text)


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    if not isinstance(text, str):
        return ""
    return URL_PATTERN.sub(" ", text)


def remove_punctuation(text: str) -> str:
    """Remove punctuation marks from text."""
    if not isinstance(text, str):
        return ""
    return NON_WORD_PATTERN.sub(" ", text)


def remove_numbers(text: str) -> str:
    """Remove numeric characters from text."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\d+", " ", text)


def remove_special_characters(text: str) -> str:
    """Remove special characters while preserving whitespace."""
    if not isinstance(text, str):
        return ""
    return NON_WORD_PATTERN.sub(" ", text)


def tokenize_text(text: str) -> List[str]:
    """Split text into tokens using NLTK when available."""
    if not isinstance(text, str):
        return []

    if word_tokenize is not None:
        try:
            return word_tokenize(text)
        except LookupError:  # pragma: no cover - NLTK data missing
            pass

    return TOKEN_PATTERN.findall(text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove NLTK stopwords from a list of tokens."""
    return [token for token in tokens if token.lower() not in STOP_WORDS]


def lemmatize_text(tokens: List[str]) -> List[str]:
    """Lemmatize tokens using spaCy when available."""
    if nlp is None:
        return tokens

    lemmatized_tokens: List[str] = []
    for token in nlp(" ".join(tokens)):
        lemma = token.lemma_.lower()
        if lemma and lemma != "-PRON-":
            lemmatized_tokens.append(lemma)
        else:
            lemmatized_tokens.append(token.text.lower())
    return lemmatized_tokens


def preprocess_text(text: str) -> str:
    """Apply the full preprocessing pipeline and return cleaned text."""
    if not isinstance(text, str):
        return ""

    text = lowercase_text(text)
    text = remove_html_tags(text)
    text = remove_urls(text)
    text = remove_numbers(text)
    text = remove_special_characters(text)

    tokens = tokenize_text(text)
    tokens = [token for token in tokens if len(token) > 1]
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_text(tokens)

    cleaned_text = " ".join(tokens)
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
    return cleaned_text
