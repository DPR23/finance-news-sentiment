"""Live headlines from Google News, and a small SQL database that remembers them."""
import sqlite3
import urllib.parse
from email.utils import parsedate_to_datetime
from pathlib import Path

import feedparser
import pandas as pd

DB_FILE = Path(__file__).parent / "news.db"
STARTER_FILE = Path(__file__).parent / "starter_news.db"  # made by prepare.py


def fetch(company, limit=50):
    query = urllib.parse.quote(f"{company} share OR stock OR results")
    for _ in range(2):  # Google sometimes sends a broken reply, so try once more
        feed = feedparser.parse(f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en")
        if feed.entries:
            break
    if feed.get("bozo") and not feed.entries:
        raise ConnectionError(f"Google News did not answer: {feed.bozo_exception}")
    return [read_entry(entry) for entry in feed.entries[:limit]]


def read_entry(entry):
    source = entry.source.title if "source" in entry else "Unknown"
    return {
        "title": entry.title.removesuffix(f" - {source}"),  # Google adds the newspaper's name to the title
        "source": source,
        "published": parsedate_to_datetime(entry.published).strftime("%Y-%m-%d"),
    }


def connect():
    db = sqlite3.connect(DB_FILE)
    db.execute(
        "CREATE TABLE IF NOT EXISTS headlines "
        "(company TEXT, title TEXT, source TEXT, published TEXT, label TEXT, PRIMARY KEY (company, title))"
    )
    return db


def save(db, company, articles, labels):
    rows = [(company, a["title"], a["source"], a["published"], label) for a, label in zip(articles, labels)]
    with db:
        db.executemany("INSERT OR REPLACE INTO headlines VALUES (?, ?, ?, ?, ?)", rows)


def saved_headlines(db, company):
    return pd.read_sql(
        "SELECT published, title, source, label FROM headlines WHERE company = ? ORDER BY published DESC", db, params=[company]
    )


def weekly_counts(db, company):
    """Headlines per label for each week, where a week starts on Monday."""
    return pd.read_sql(
        "SELECT date(published, 'weekday 0', '-6 days') AS week, label, COUNT(*) AS headlines "
        "FROM headlines WHERE company = ? GROUP BY week, label",
        db, params=[company], parse_dates=["week"],
    )
