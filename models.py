"""Three ways to label a headline as positive, negative or neutral."""
import functools
from pathlib import Path

LABELS = ["positive", "neutral", "negative"]
MODEL_FILE = Path(__file__).parent / "model.joblib"

# The large libraries are imported inside the functions, so the web page can open before they load.


def textblob_labels(titles):
    """Looks words up in a general English word list. It has never seen finance news."""
    from textblob import TextBlob

    scores = [TextBlob(title).sentiment.polarity for title in titles]
    return ["positive" if s > 0.05 else "negative" if s < -0.05 else "neutral" for s in scores]


def train_logistic(titles, labels):
    """Learns from our own training headlines which words and word pairs go with each label."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=1000))
    return model.fit(titles, labels)


@functools.cache  # load the model only once, because it takes a few seconds
def load_finbert():
    from transformers import pipeline

    return pipeline("text-classification", model="ProsusAI/finbert")


def finbert_labels(titles):
    """A large language model already trained on finance text by Prosus. We use it as it is, with no training of our own."""
    return [result["label"] for result in load_finbert()(list(titles), batch_size=32, truncation=True)]


@functools.cache
def load_best():
    """The model that did best in compare.py. It is trained once and saved, because training is slow on a small server."""
    import joblib

    if not MODEL_FILE.exists():
        from compare import split

        train, _ = split()
        joblib.dump(train_logistic(train["title"], train["label"]), MODEL_FILE)
    return joblib.load(MODEL_FILE)
