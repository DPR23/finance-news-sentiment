"""The web page. Run it with: streamlit run app.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import models
import news
from compare import RESULTS, split

COLOURS = {"positive": "#257de0", "neutral": "#b5b5b5", "negative": "#ec4647"}

@st.cache_resource  # train once, then reuse
def load_model():
    """The model that did best in compare.py."""
    train, _ = split()
    return models.train_logistic(train["title"], train["label"])


st.set_page_config(page_title="Finance News Sentiment", layout="wide")
st.title("Finance News Sentiment")
st.write("Reads the latest headlines about a company and labels each one as positive, neutral or negative.")

live, comparison = st.tabs(["Live news", "Which model is best?"])

with live:
    db = news.connect()
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    company = left.text_input("Company", value="Infosys").strip()
    clicked = right.button("Get latest headlines", type="primary")
    seen = st.session_state.setdefault("seen", set())  # companies already looked up in this visit
    if company and (clicked or company not in seen):
        seen.add(company)
        try:
            with st.spinner("Reading headlines"):
                articles = news.fetch(company)
                if articles:
                    news.save(db, company, articles, load_model().predict([a["title"] for a in articles]))
        except Exception as error:
            st.error(f"Could not get headlines: {error}")

    saved = news.saved_headlines(db, company)
    if saved.empty:
        st.info("No headlines saved for this company yet.")
    else:
        for column, label in zip(st.columns(3), models.LABELS):
            count = (saved["label"] == label).sum()
            column.metric(label.capitalize(), f"{count / len(saved):.0%}", f"{count} headlines", delta_color="off", delta_arrow="off")

        counts = news.weekly_counts(db, company)
        chart = go.Figure()
        for label in models.LABELS:
            rows = counts[counts["label"] == label]
            chart.add_bar(x=rows["week"], y=rows["headlines"], name=label.capitalize(), marker_color=COLOURS[label])
        chart.update_layout(
            title=f"Headlines about {company} per week", barmode="stack", bargap=0.2, hovermode="x unified",
            legend=dict(orientation="h", y=1.08, traceorder="normal"), margin=dict(t=90), yaxis_title="Headlines",
        )
        chart.update_traces(marker_line=dict(color="white", width=2))
        st.plotly_chart(chart, width="stretch")
        st.dataframe(saved, width="stretch", hide_index=True)

with comparison:
    if (RESULTS / "scores.csv").exists():
        scores = pd.read_csv(RESULTS / "scores.csv")
        predictions = pd.read_csv(RESULTS / "predictions.csv")
        st.write(f"Each model labelled the same {len(predictions):,} Indian finance headlines, which people had already labelled.")
        st.dataframe(scores, width="stretch", hide_index=True)
        st.caption("Macro F1 is the average score across the three labels, so a model cannot do well by ignoring one of them.")
        best = scores.loc[scores["Macro F1"].idxmax(), "Model"]
        wrong = predictions[predictions[best] != predictions["label"]]
        st.write(f"{best} did best, so the live page uses it. It still got {len(wrong):,} wrong. Some examples:")
        st.dataframe(wrong[["title", "label", best]].head(20), width="stretch", hide_index=True)
    else:
        st.info("Run `python compare.py` first.")
