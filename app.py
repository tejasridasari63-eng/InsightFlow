
import streamlit as st
import tensorflow as tf
import joblib
import re

# Page Configuration
st.set_page_config(
    page_title="InsightFlow",
    page_icon="📊",
    layout="wide"
)

# Load Saved Models
@st.cache_resource
def load_models():

    sentiment_model = tf.keras.models.load_model(
        "insightflow_models/sentiment_lstm.keras"
    )

    tokenizer = joblib.load(
        "insightflow_models/sentiment_tokenizer.pkl"
    )

    sentiment_encoder = joblib.load(
        "insightflow_models/sentiment_label_encoder.pkl"
    )

    intent_model = joblib.load(
        "insightflow_models/intent_lr_model.pkl"
    )

    intent_tfidf = joblib.load(
        "insightflow_models/intent_tfidf.pkl"
    )

    intent_encoder = joblib.load(
        "insightflow_models/intent_encoder.pkl"
    )

    topic_vectorizer = joblib.load(
        "insightflow_models/topic_vectorizer.pkl"
    )

    nmf_model = joblib.load(
        "insightflow_models/nmf_model.pkl"
    )

    return (
        sentiment_model, tokenizer, sentiment_encoder,
        intent_model, intent_tfidf, intent_encoder,
        topic_vectorizer, nmf_model
    )


# Load models
(
    sentiment_model, tokenizer, sentiment_encoder,
    intent_model, intent_tfidf, intent_encoder,
    topic_vectorizer, nmf_model
) = load_models()


# Text Cleaning
def clean_text(text):

    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Dashboard Heading
st.title("📊 InsightFlow")
st.subheader("Intelligent Customer Feedback & Complaint Analysis System")

st.write(
    "Analyze customer feedback using Machine Learning, "
    "Deep Learning and Natural Language Processing."
)

st.divider()


# Customer Input
st.subheader("Customer Feedback Analysis")

customer_message = st.text_area(
    "Enter Customer Review or Complaint:",
    placeholder="Example: I am very disappointed. My bank card has not arrived.",
    height=120
)


# Analyze Button
if st.button("Analyze Feedback", type="primary"):

    if not customer_message.strip():

        st.warning("Please enter a customer message.")

    else:

        cleaned_message = clean_text(customer_message)

        # Sentiment Prediction
        sequence = tokenizer.texts_to_sequences(
            [cleaned_message]
        )

        padded_sequence = tf.keras.preprocessing.sequence.pad_sequences(
            sequence,
            maxlen=200,
            padding="post",
            truncating="post"
        )

        sentiment_probabilities = sentiment_model.predict(
            padded_sequence,
            verbose=0
        )[0]

        sentiment_index = sentiment_probabilities.argmax()

        sentiment = sentiment_encoder.inverse_transform(
            [sentiment_index]
        )[0]

        sentiment_confidence = (
            sentiment_probabilities[sentiment_index] * 100
        )

        # Intent Prediction
        intent_features = intent_tfidf.transform(
            [cleaned_message]
        )

        intent_probabilities = intent_model.predict_proba(
            intent_features
        )[0]

        intent_index = intent_probabilities.argmax()

        intent = intent_encoder.inverse_transform(
            [intent_index]
        )[0]

        intent_confidence = (
            intent_probabilities[intent_index] * 100
        )

        # Topic Prediction
        topic_features = topic_vectorizer.transform(
            [cleaned_message]
        )

        topic_scores = nmf_model.transform(topic_features)[0]

        topic_index = topic_scores.argmax()

        feature_names = topic_vectorizer.get_feature_names_out()

        top_word_indices = nmf_model.components_[
            topic_index
        ].argsort()[-10:][::-1]

        topic_keywords = [
            feature_names[i] for i in top_word_indices
        ]

        # Display Results
        st.divider()
        st.subheader("Analysis Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Predicted Sentiment", sentiment)
            st.metric(
                "Sentiment Confidence",
                f"{sentiment_confidence:.2f}%"
            )

        with col2:
            st.metric("Customer Intent", intent)
            st.metric(
                "Intent Confidence",
                f"{intent_confidence:.2f}%"
            )

        st.subheader("Identified Complaint Topic")

        st.write(f"Topic {topic_index + 1}")

        st.write("Important Keywords:")

        st.write(", ".join(topic_keywords))

        st.success("Customer feedback analysis completed!")

st.divider()

st.caption(
    "InsightFlow | Customer Feedback Intelligence System"
)
