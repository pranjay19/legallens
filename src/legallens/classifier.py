from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_query_classifier() -> Pipeline:
    """Create a TF-IDF + LogisticRegression pipeline for legal/policy query routing."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )


def train_and_evaluate(
    train_texts: list[str],
    train_labels: list[str],
    test_texts: list[str],
    test_labels: list[str],
) -> tuple[Pipeline, float]:
    """Train the classifier and return the fitted pipeline plus test accuracy."""
    if not train_texts or len(train_texts) != len(train_labels):
        raise ValueError("train_texts and train_labels must be non-empty and equal length.")
    if len(set(train_labels)) < 2:
        raise ValueError("train_labels must contain at least 2 distinct classes.")
    if not test_texts or len(test_texts) != len(test_labels):
        raise ValueError("test_texts and test_labels must be non-empty and equal length.")

    model = build_query_classifier()
    model.fit(train_texts, train_labels)
    accuracy = float(model.score(test_texts, test_labels))
    return model, round(accuracy, 4)


def predict_category(model: Pipeline, text: str) -> str:
    """Predict a single category label for an incoming query."""
    if not text.strip():
        raise ValueError("text cannot be empty.")
    prediction = model.predict([text])
    return str(prediction[0])