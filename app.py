"""Streamlit app for sentiment analysis of movie reviews."""

from __future__ import annotations

import streamlit as st

from src.model_pipeline import BEST_MODEL_PATH, VECTORIZER_PATH, load_artifacts, predict_sentiment

st.set_page_config(page_title="Sentiment Analysis", page_icon="🎬", layout="wide")

st.markdown(
    """
    <div style='background-color:#0f172a; padding:20px; border-radius:10px;'>
        <h1 style='color:white; margin:0;'>🎬 Sentiment Analysis of Movie Reviews</h1>
        <p style='color:#cbd5e1; margin-top:8px;'>A production-style NLP project for classifying movie reviews as positive or negative.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

with st.sidebar:
    st.header("Model Settings")
    model_path = st.text_input("Model path", value=str(BEST_MODEL_PATH))
    vectorizer_path = st.text_input("Vectorizer path", value=str(VECTORIZER_PATH))

st.caption("Built with Python, scikit-learn, NLTK, spaCy, and Streamlit.")
review_text = st.text_area(
    "Enter a movie review",
    height=220,
    placeholder="Example: This movie was amazing, emotional, and beautifully acted.",
)

if st.button("Analyze Sentiment", use_container_width=True):
    if not review_text.strip():
        st.warning("Please enter a review before analyzing it.")
    else:
        try:
            model, vectorizer = load_artifacts(model_path, vectorizer_path)
            prediction, confidence = predict_sentiment(review_text, model, vectorizer)
            confidence_percent = round(confidence * 100, 2)

            sentiment_color = "green" if prediction.lower() == "positive" else "red"
            st.markdown(
                f"<h2 style='color:{sentiment_color};'>Predicted Sentiment: {prediction.upper()}</h2>",
                unsafe_allow_html=True,
            )
            st.metric("Confidence", f"{confidence_percent}%")
            st.progress(min(confidence_percent / 100, 1.0))
        except FileNotFoundError:
            st.error("Model or vectorizer file was not found. Train the models first using the training script.")
        except Exception as exc:
            st.error(f"An error occurred: {exc}")
