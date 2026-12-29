"""Saves the trained model and some starter headlines, so that the page opens quickly.

Both files are kept in the repo. Run this again to refresh them: python prepare.py
"""
import models
import news

COMPANIES = ["Infosys", "HDFC Bank", "Reliance Industries"]


def main():
    models.MODEL_FILE.unlink(missing_ok=True)
    model = models.load_best()  # trains and saves the model
    news.STARTER_FILE.unlink(missing_ok=True)
    news.DB_FILE = news.STARTER_FILE
    db = news.connect()
    for company in COMPANIES:
        try:
            articles = news.fetch(company)
            news.save(db, company, articles, model.predict([a["title"] for a in articles]))
            print(f"Saved {len(articles)} headlines about {company}")
        except Exception as error:  # the page still works without starter headlines
            print(f"Skipped {company}: {error}")


if __name__ == "__main__":
    main()
