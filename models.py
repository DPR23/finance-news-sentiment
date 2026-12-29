"""Three ways to label a headline as positive, negative or neutral."""
import functools

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from textblob import TextBlob

LABELS = ["positive", "neutral", "negative"]


def textblob_labels(titles):
    """Looks words up in a general English word list. It has never seen finance news."""
    scores = [TextBlob(title).sentiment.polarity for title in titles]
    return ["positive" if s > 0.05 else "negative" if s < -0.05 else "neutral" for s in scores]


def train_logistic(titles, labels):
    """Learns from our own training headlines which words and word pairs go with each label."""
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=1000))
    return model.fit(titles, labels)


@functools.cache  # load the model only once, because it takes a few seconds
def load_finbert():
    from transformers import pipeline

    return pipeline("text-classification", model="ProsusAI/finbert")


def finbert_labels(titles):
    """A large language model already trained on finance text by Prosus. We use it as it is, with no training of our own."""
    return [result["label"] for result in load_finbert()(list(titles), batch_size=32, truncation=True)]
