"""ReviewRadar - Streamlit version of the demo (deployed on Streamlit Community Cloud).

Same features as the Gradio app (app.py): single review with confidence and aspects,
and bulk CSV with sentiment distribution, top keywords per sentiment and a download.

Run locally:  streamlit run streamlit_app.py
"""
import os
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.insights import ctfidf_keywords, find_aspects
from src.preprocess import normalise

HUB_MODEL_ID = os.getenv("MODEL_ID", "fateemah26/reviewradar-sentiment")
LOCAL_MODEL = Path(__file__).parent / "models" / "transformer"
MAX_LEN = 128
MAX_BULK_ROWS = 1000
COLORS = {"negative": "#d9534f", "neutral": "#9e9e9e", "positive": "#5cb85c"}
EMOJI = {"negative": "🔴", "neutral": "⚪", "positive": "🟢"}
EXAMPLES = [
    "Product bohat acha hai, quality zabardast aur delivery bhi time pe hui!",
    "Bilkul bakwaas cheez hai, paise zaya ho gaye. Kabhi mat lena.",
    "Quality achi hai lekin delivery bohat late thi.",
    "The phone works fine but the battery could be better.",
    "Terrible packaging, the item arrived broken and support never replied.",
    "Absolutely love it, great value for money and arrived early!",
    "Theek hai, jitni price hai utna hi maal hai.",
]

st.set_page_config(page_title="ReviewRadar", page_icon="📡", layout="wide")


@st.cache_resource(show_spinner="Loading the sentiment model (first time only)...")
def load_model():
    source = str(LOCAL_MODEL) if (LOCAL_MODEL / "config.json").exists() else HUB_MODEL_ID
    tok = AutoTokenizer.from_pretrained(source)
    mdl = AutoModelForSequenceClassification.from_pretrained(source, dtype=torch.float32).eval()
    return tok, mdl


tokenizer, model = load_model()
LABELS = [model.config.id2label[i] for i in range(model.config.num_labels)]


@torch.no_grad()
def predict(texts, batch_size=32):
    """Class probabilities (n, 3) for raw texts, using the same cleaning as training."""
    clean = [normalise(t) for t in texts]
    out = []
    for i in range(0, len(clean), batch_size):
        enc = tokenizer(clean[i:i + batch_size], truncation=True, max_length=MAX_LEN,
                        padding=True, return_tensors="pt")
        out.append(torch.softmax(model(**enc).logits, dim=-1))
    return torch.cat(out).numpy()


def pick_text_column(df):
    for c in df.columns:
        if str(c).strip().lower() in {"text", "review", "reviews", "comment", "comments", "content", "review_text"}:
            return c
    text_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
    return max(text_cols, key=lambda c: df[c].astype(str).str.len().mean()) if text_cols else None


# ---------------- header + sidebar ----------------
st.title("📡 ReviewRadar")
st.write("Sentiment analysis for customer reviews in **English and Roman Urdu**, using a fine-tuned "
         "XLM-RoBERTa model. Paste one review, or upload a CSV to analyse many at once.")
with st.sidebar:
    st.header("About")
    st.markdown(
        "- **Model:** [fateemah26/reviewradar-sentiment](https://huggingface.co/fateemah26/reviewradar-sentiment)\n"
        "- **Code:** [GitHub](https://github.com/khatabfatima26/Week-5-ReviewRadar)\n\n"
        "Test macro F1: **0.677** (TF-IDF baseline: 0.637) on 2,544 English + Roman Urdu reviews.")
    st.caption("Mixed reviews are split into clauses, and each clause that mentions price, delivery "
               "or quality gets its own sentiment.")

single_tab, bulk_tab = st.tabs(["Single review", "Bulk CSV"])

# ---------------- single review ----------------
with single_tab:
    left, right = st.columns(2)
    with left:
        example = st.selectbox("Try an example (or type your own below)", ["-"] + EXAMPLES)
        text = st.text_area("Review", value="" if example == "-" else example, height=120,
                            placeholder="e.g. Delivery late thi lekin product acha hai")
        go = st.button("Analyse", type="primary")
    with right:
        if go and text.strip():
            start = time.time()
            p = predict([text])[0]
            best = int(p.argmax())
            st.subheader(f"{EMOJI[LABELS[best]]} {LABELS[best]}  ·  {p[best]:.0%} confidence")
            for i, label in enumerate(LABELS):
                st.progress(float(p[i]), text=f"{EMOJI[label]} {label}: {p[i]:.1%}")

            aspects = find_aspects(text)
            if aspects:
                ap = predict([clause for _, clause in aspects])
                st.markdown("**Aspects mentioned (price / delivery / quality)**")
                st.dataframe(pd.DataFrame([
                    {"aspect": a, "text": c, "sentiment": f"{EMOJI[LABELS[int(q.argmax())]]} {LABELS[int(q.argmax())]}",
                     "confidence": round(float(q.max()), 3)} for (a, c), q in zip(aspects, ap)]),
                    hide_index=True, width="stretch")
            st.caption(f"⏱️ {time.time() - start:.2f} s on CPU")
        elif go:
            st.warning("Please enter a review first.")

# ---------------- bulk CSV ----------------
with bulk_tab:
    st.write("Upload a CSV with one review per row. The review column is detected automatically "
             f"(name it `text` or `review` to be safe). Up to {MAX_BULK_ROWS:,} rows.")
    upload = st.file_uploader("Reviews CSV", type=["csv"])
    use_sample = st.checkbox("Use the sample file (40 English + Roman Urdu reviews)")
    source = upload if upload is not None else (Path(__file__).parent / "examples" / "sample_reviews.csv"
                                                if use_sample else None)

    if source is not None and st.button("Analyse CSV", type="primary"):
        start = time.time()
        df = pd.read_csv(source, encoding_errors="replace")
        col = pick_text_column(df)
        if col is None:
            st.error("No text column found. Name your review column 'text' or 'review'.")
            st.stop()
        df = df.dropna(subset=[col])
        note = ""
        if len(df) > MAX_BULK_ROWS:
            note = f" (first {MAX_BULK_ROWS:,} of {len(df):,} rows)"
            df = df.head(MAX_BULK_ROWS)
        with st.spinner(f"Analysing {len(df):,} reviews..."):
            probs = predict(df[col].astype(str).tolist())
        df["sentiment"] = [LABELS[i] for i in probs.argmax(1)]
        df["confidence"] = probs.max(1).round(3)

        counts = (df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
                  .rename_axis("sentiment").reset_index(name="reviews"))
        total = len(df)
        st.markdown(f"**{total:,} reviews analysed** from column `{col}`{note} in {time.time() - start:.1f} s")
        cols = st.columns(3)
        for c, r in zip(cols, counts.itertuples()):
            c.metric(f"{EMOJI[r.sentiment]} {r.sentiment}", f"{r.reviews}  ({r.reviews / total:.0%})")

        chart_col, kw_col = st.columns(2)
        with chart_col:
            chart = (alt.Chart(counts).mark_bar()
                     .encode(x=alt.X("sentiment:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)),
                             y=alt.Y("reviews:Q", title="reviews"),
                             color=alt.Color("sentiment:N", legend=None,
                                             scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values()))))
                     .properties(title="Sentiment distribution", height=300))
            st.altair_chart(chart, width="stretch")
        with kw_col:
            kw = ctfidf_keywords(df[col].astype(str), df["sentiment"], top_n=6)
            st.markdown("**Top keywords per sentiment**")
            st.dataframe(pd.DataFrame([{"sentiment": f"{EMOJI[s]} {s}",
                                        "top keywords": ", ".join(w for w, _ in words) or "-"}
                                       for s, words in kw.items()]), hide_index=True, width="stretch")

        st.download_button("Download predictions (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="reviewradar_predictions.csv", mime="text/csv")
        with st.expander("Preview predictions"):
            st.dataframe(df.head(50), hide_index=True, width="stretch")
