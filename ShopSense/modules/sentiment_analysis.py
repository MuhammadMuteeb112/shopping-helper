import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import config
from modules.preprocessing import preprocess_text

LABELS = ["negative", "neutral", "positive"]
RATING_LABELS = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}


def evaluate_model(model, x_test, y_test):
    predicted = model.predict(x_test)
    report = classification_report(y_test, predicted, labels=LABELS, output_dict=True, zero_division=0)
    macro = report["macro avg"]
    return {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": macro["precision"],
        "recall": macro["recall"],
        "macro_f1": macro["f1-score"],
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=LABELS),
        "classification_report": report,
    }


def train_sentiment_model(reviews):
    data = reviews[["review_text", "rating"]].dropna().copy()
    data["label"] = data.rating.map(RATING_LABELS)
    data["text"] = data.review_text.apply(preprocess_text)
    data = data[data.text != ""].dropna(subset=["label"])
    # Keep repeated wording out of the test set if it is already in training.
    data = data.drop_duplicates("text")
    y = data.label
    counts = y.value_counts()
    if len(counts) < 2 or len(y) < 5:
        raise ValueError("Too few labelled reviews to train sentiment.")
    stratify = y if counts.min() >= 2 and (len(y) + 4) // 5 >= len(counts) else None
    x_train, x_test, y_train, y_test = train_test_split(
        data.text, y, test_size=0.2, random_state=config.SEED, stratify=stratify
    )
    if y_train.nunique() < 2:
        raise ValueError("Training needs at least two sentiment classes.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(**config.TFIDF)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced",
                                          random_state=config.SEED)),
    ])
    model.fit(x_train, y_train)
    metrics = evaluate_model(model, x_test, y_test)
    metrics["train_size"] = len(x_train)
    metrics["test_size"] = len(x_test)
    config.MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL)
    return model, metrics


def predict_multiple_reviews(texts, model):
    cleaned = [preprocess_text(text) for text in texts]
    valid = [text for text in cleaned if text]
    if not valid or model is None:
        return [None] * len(cleaned)
    predictions = iter(model.predict(valid))
    return [str(next(predictions)) if text else None for text in cleaned]


def predict_sentiment(text, model):
    return predict_multiple_reviews([text], model)[0]
