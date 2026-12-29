"""Run with: pytest"""
import feedparser

import compare
import models
import news

FEED = """<rss version="2.0"><channel><item>
<title>Infosys raises guidance - Mint</title><pubDate>Mon, 28 Dec 2026 08:30:00 GMT</pubDate>
<source url="https://example.com">Mint</source></item></channel></rss>"""


def test_headlines_have_one_clear_label_and_no_repeats():
    data = compare.load_headlines()
    assert set(data["label"]) == set(models.LABELS)
    assert not data["title"].str.lower().str.strip().duplicated().any()


def test_no_headline_is_in_both_training_and_test_sets():
    train, test = compare.split()
    assert not set(train["title"]) & set(test["title"])


def test_textblob_labels():
    assert models.textblob_labels(["Great results", "Terrible results", "Results on Monday"]) == ["positive", "negative", "neutral"]


def test_logistic_learns_from_examples():
    titles = ["profit rises", "profit rises again", "shares fall", "shares fall again"]
    model = models.train_logistic(titles, ["positive", "positive", "negative", "negative"])
    assert list(model.predict(["profit rises today", "shares fall today"])) == ["positive", "negative"]


def test_reading_a_google_news_entry():
    entry = feedparser.parse(FEED).entries[0]
    assert news.read_entry(entry) == {"title": "Infosys raises guidance", "source": "Mint", "published": "2026-12-28"}


def test_saving_twice_keeps_one_copy_and_counts_by_week(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "DB_FILE", tmp_path / "test.db")
    db = news.connect()
    articles = [
        {"title": "A", "source": "Mint", "published": "2026-12-21"},
        {"title": "B", "source": "Mint", "published": "2026-12-27"},
    ]
    for _ in range(2):
        news.save(db, "Infosys", articles, ["positive", "negative"])
    news.save(db, "TCS", articles, ["neutral", "neutral"])
    assert len(news.saved_headlines(db, "Infosys")) == 2
    counts = news.weekly_counts(db, "Infosys")
    assert counts["headlines"].tolist() == [1, 1]
    assert set(counts["week"].dt.strftime("%Y-%m-%d")) == {"2026-12-21"}  # Monday of that week


def test_a_broken_reply_from_google_is_tried_again(monkeypatch):
    replies = [feedparser.parse("not a feed"), feedparser.parse(FEED)]
    monkeypatch.setattr(news.feedparser, "parse", lambda url: replies.pop(0))
    assert len(news.fetch("Infosys")) == 1
