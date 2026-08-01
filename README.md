# Sentiment Analysis of Movie Reviews using Machine Learning

## 🚀 Live Demo

https://sentiment-analysis-hb4azcehwubc8ftc2durw2.streamlit.app/

## Project Overview
This project builds a complete Natural Language Processing (NLP) pipeline to classify movie reviews as positive or negative. It uses multiple machine learning models, compares their performance, and provides both a command-line prediction interface and a Streamlit web application for interactive use.

## Features
- Loads and cleans IMDb movie review data
- Preprocesses text using HTML removal, URL removal, punctuation cleanup, tokenization, stopword removal, and lemmatization
- Trains and compares four models:
  - Logistic Regression
  - Naive Bayes
  - Support Vector Machine
  - Random Forest
- Evaluates models using accuracy, precision, recall, F1 score, classification report, and confusion matrix
- Saves the best model and TF-IDF vectorizer using Joblib
- Provides a Streamlit dashboard for real-time sentiment analysis

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- spaCy
- Streamlit
- Joblib
- Matplotlib
- Seaborn

## Dataset
The project uses the IMDb movie review dataset with the following columns:
- review
- sentiment

If the dataset is not present, the project can create a compact sample dataset automatically.

## Installation
```bash
pip install -r requirements.txt
```

## Project Structure
```text
ML_folder/
├── app.py
├── predict.py
├── train.py
├── requirements.txt
├── README.md
├── data/
├── models/
├── notebooks/
└── src/
```

## How to Run
### Train the models
```bash
python train.py
```

### Predict from the command line
```bash
python predict.py "This movie was amazing and beautifully acted"
```

### Launch the Streamlit app
```bash
streamlit run app.py
```

## Sample Output
```text
Sentiment: Positive
Confidence: 92.34%
```

## Future Scope
- Add spaCy-based advanced NLP preprocessing
- Use deep learning models such as LSTM or BERT
- Deploy the app on Streamlit Cloud or Heroku
- Add visual dashboards for model comparison
