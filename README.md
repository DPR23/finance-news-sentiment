# Finance News Sentiment

Labels finance headlines as positive, neutral or negative, and compares three ways of doing it.

**Live demo:** https://finance-news-sentiment-6jwk.onrender.com (free hosting, so the first visit can take up to a minute)

![The app](screenshot.png)

## Result

Each model labelled the same 1,893 Indian finance headlines, kept aside from training.

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| TextBlob (general English word list) | 46.1% | 0.436 |
| FinBERT (large finance model, used as it is) | 71.4% | 0.717 |
| **TF-IDF + logistic regression, trained on 7,568 headlines** | **81.8%** | **0.818** |

The small model won because it learned from headlines like the ones it was tested on. FinBERT had never seen Indian headlines or this dataset's labelling style. For example, the dataset often marks a plain quarterly result as neutral, even when it reports a loss. The live app uses the logistic regression: it is the most accurate here, and FinBERT is a 438 MB download.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

To repeat the comparison (downloads FinBERT):

```bash
pip install transformers torch
python compare.py
```

Run the tests with `pytest`.

## How it works

| File | What it does |
| --- | --- |
| `compare.py` | Splits the labelled headlines 80/20, tests the three models, saves the scores in `results/` |
| `models.py` | The three models |
| `news.py` | Gets live headlines from Google News and stores them in SQLite |
| `prepare.py` | Saves the trained model and starter headlines, so the page opens quickly |
| `app.py` | The web page |

## Limits

- The training headlines are from 2011 to 2015, so newer words and topics are unknown to the model.
- The test headlines come from the same dataset as the training ones. Accuracy on today's news may be lower and has not been measured.
- Only headlines with one clear label are used: 9,461 of 10,753 after removing repeats.
- Next step: train FinBERT further on the same headlines and compare again.

## Credits

- Headlines: [SEntFiN 1.0](https://github.com/pyRis/SEntFiN) by Ankur Sinha, Satishwar Kedas, Rishu Kumar and Pekka Malo (MIT licence, in `dataset/LICENSE`)
- [FinBERT](https://huggingface.co/ProsusAI/finbert) by Prosus (CC BY-NC-SA 4.0, non-commercial use only)
