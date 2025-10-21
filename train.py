from __future__ import annotations

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline


def build_pipeline() -> Pipeline:
    """Return a reusable text classification pipeline."""
    return Pipeline(
        steps=[
            ("vectorizer", TfidfVectorizer(stop_words="english", max_features=20000)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )


def main() -> None:
    """Train classifier on a subset of 20 Newsgroups and print evaluation."""
    categories = ["sci.med", "sci.space", "rec.sport.baseball", "talk.politics.misc"]

    train_data = fetch_20newsgroups(subset="train", categories=categories)
    test_data = fetch_20newsgroups(subset="test", categories=categories)

    pipeline = build_pipeline()
    pipeline.fit(train_data.data, train_data.target)

    predictions = pipeline.predict(test_data.data)

    accuracy = accuracy_score(test_data.target, predictions)
    print(f"Accuracy: {accuracy:.3f}")
    print(classification_report(test_data.target, predictions, target_names=categories))

    for idx, text in enumerate(test_data.data[:5]):
        predicted_label = categories[predictions[idx]]
        actual_label = categories[test_data.target[idx]]
        print(f"Sample {idx + 1}: predicted={predicted_label}, actual={actual_label}")
        snippet = " ".join(text.split())
        print(f"Text snippet: {snippet[:120]}...")
        print("-" * 40)


if __name__ == "__main__":
    main()
