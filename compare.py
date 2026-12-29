"""Tests the three models on headlines we kept aside. Run it with: python compare.py

FinBERT needs two extra packages: pip install transformers torch
"""
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

import models

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def load_headlines():
    """Indian finance headlines labelled by people, from the SEntFiN dataset.

    SEntFiN labels each company in a headline. We keep headlines where all of them agree,
    so that the whole headline has one clear label.
    """
    data = pd.read_csv(HERE / "dataset" / "SEntFiN.csv")
    labels = data["Decisions"].map(lambda text: set(re.findall(r": ?['\"](positive|negative|neutral)['\"]", text)))
    data = data[labels.map(len) == 1].assign(label=labels.map(lambda found: next(iter(found), None)))
    data = data.rename(columns={"Title": "title"})[["title", "label"]]
    return data[~data["title"].str.lower().str.strip().duplicated()]


def split():
    """Keep 20% of headlines aside for testing. The split is the same every time."""
    data = load_headlines()
    return train_test_split(data, test_size=0.2, random_state=42, stratify=data["label"])


def main():
    train, test = split()
    print(f"{len(train)} training headlines, {len(test)} test headlines")
    predictions = {
        "TextBlob": models.textblob_labels(test["title"]),
        "Logistic regression": list(models.train_logistic(train["title"], train["label"]).predict(test["title"])),
        "FinBERT": models.finbert_labels(test["title"]),
    }

    RESULTS.mkdir(exist_ok=True)
    scores = pd.DataFrame(
        {
            "Model": name,
            "Accuracy": accuracy_score(test["label"], found),
            "Macro F1": f1_score(test["label"], found, average="macro"),
            **{f"F1 {label}": f1_score(test["label"], found, labels=[label], average=None)[0] for label in models.LABELS},
        }
        for name, found in predictions.items()
    ).round(3)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    print(scores.to_string(index=False))

    test.assign(**predictions).to_csv(RESULTS / "predictions.csv", index=False)
    for name, found in predictions.items():
        print(f"\n{name}: rows are the true label, columns are the model's label")
        print(pd.DataFrame(confusion_matrix(test["label"], found, labels=models.LABELS), models.LABELS, models.LABELS))


if __name__ == "__main__":
    main()
