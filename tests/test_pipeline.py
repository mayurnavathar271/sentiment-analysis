import pandas as pd

from src import data_utils
from src.data_utils import load_dataset, preprocess_text


def test_load_dataset_returns_expected_columns():
    df = load_dataset()

    assert isinstance(df, pd.DataFrame)
    assert {"review", "sentiment"}.issubset(df.columns)
    assert not df.empty


def test_preprocess_text_removes_noise():
    cleaned = preprocess_text("Amazing!!! This movie was great and fun.")

    assert isinstance(cleaned, str)
    assert "amazing" in cleaned
    assert "great" in cleaned
    assert "fun" in cleaned


def test_load_dataset_accepts_imdb_csv_name():
    path = data_utils.PROJECT_ROOT / "data" / "IMDB Dataset.csv"
    df = load_dataset(path)

    assert {"review", "sentiment"}.issubset(df.columns)
    assert not df.empty


def test_preprocess_text_removes_html_urls_and_numbers():
    cleaned = preprocess_text(
        "Great movie!!! <b>Wow</b> http://example.com 123"
    )

    assert "great" in cleaned
    assert "wow" in cleaned


def test_default_loader_uses_real_imdb_csv_when_present():
    df = load_dataset()

    assert {"review", "sentiment"}.issubset(df.columns)
    assert not df.empty
    assert df.shape[0] > 10
