
# InsightFlow – Intelligent Customer Feedback & Complaint Analysis System

## Project Overview

InsightFlow is an intelligent customer feedback analysis system that uses Machine Learning, Deep Learning and Natural Language Processing (NLP) to analyze customer reviews and banking complaints.

The system identifies customer sentiment, predicts complaint intent and discovers common topics from customer feedback.

## Key Features

- Sentiment Analysis using Logistic Regression and LSTM.
- Customer Intent Classification using Logistic Regression.
- Topic Discovery using TF-IDF and Non-negative Matrix Factorization (NMF).
- Confidence scores for predictions.
- Interactive Streamlit dashboard.
- Real-time customer feedback analysis.

## Technologies Used

- Python
- Google Colab
- TensorFlow / Keras
- Scikit-learn
- NLP
- Pandas and NumPy
- Matplotlib and Seaborn
- Streamlit

## Datasets

### 1. Sentiment Analysis
Dataset: Yelp Review Full

Dataset source: `Yelp/yelp_review_full`

Used for three-class sentiment classification:
- Negative
- Neutral
- Positive

Sentiment labels are derived from review ratings.

### 2. Intent Classification
Dataset: Banking77

Dataset source: `PolyAI/banking77`

Used to classify customer banking queries into 77 intent categories.

### 3. Topic Analysis
TF-IDF and NMF are used to discover 10 topics from banking feedback.

## Model Performance

| Model | Accuracy |
|---|---:|
| Sentiment – Logistic Regression | 78.78% |
| Sentiment – LSTM | 74.61% |
| Intent – Logistic Regression | 85.94% |

Accuracy values are based on the test datasets used in this project.
## Download Trained LSTM Model

The trained sentiment analysis LSTM model is available in the GitHub Release.

[Download sentiment_lstm.keras – InsightFlow v1.0](https://github.com/tejasridasari63-eng/InsightFlow/releases/tag/v1.0)

After downloading, place the model file in the project directory where `app.py` expects it.

## Project Structure

```text
InsightFlow/
│
├── app.py
├── README.md
├── insightflow_model_results.csv
│
└── insightflow_models/
    ├── sentiment_lstm.keras
    ├── sentiment_tokenizer.pkl
    ├── sentiment_label_encoder.pkl
    ├── intent_lr_model.pkl
    ├── intent_tfidf.pkl
    ├── intent_encoder.pkl
    ├── topic_vectorizer.pkl
    └── nmf_model.pkl
