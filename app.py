"""ReviewRadar - Roman Urdu & English review sentiment (Gradio app).

Runs locally (`python app.py`) and on Hugging Face Spaces.
The model loads from models/transformer if it exists (after you train locally),
otherwise from the Hugging Face Hub.
"""
import os
import tempfile
import time
from pathlib import Path

import gradio as gr
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.insights import ctfidf_keywords, find_aspects
from src.preprocess import normalise

HUB_MODEL_ID = os.getenv("MODEL_ID", "fateemah26/reviewradar-sentiment")
LOCAL_MODEL = Path(__file__).parent / "models" / "transformer"
MODEL_SOURCE = str(LOCAL_MODEL) if (LOCAL_MODEL / "config.json").exists() else HUB_MODEL_ID
MAX_LEN = 128
MAX_BULK_ROWS = 1000

torch.set_num_threads(max(1, os.cpu_count() or 1))
tokenizer = AutoTokenizer.from_pretrained(MODEL_SOURCE)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_SOURCE, dtype=torch.float32).eval()
LABELS = [model.config.id2label[i] for i in range(model.config.num_labels)]
EMOJI = {"negative": "🔴", "neutral": "⚪", "positive": "🟢"}


@torch.no_grad()
def predict(texts, batch_size=32):
    """Return a (n, 3) array of class probabilities for raw texts."""
    clean = [normalise(t) for t in texts]
    probs = []
    for i in range(0, len(clean), batch_size):
        enc = tokenizer(clean[i:i + batch_size], truncation=True, max_length=MAX_LEN,
                        padding=True, return_tensors="pt")
        probs.append(torch.softmax(model(**enc).logits, dim=-1))
    return torch.cat(probs).numpy()


# ---------------- single review ----------------
def analyse_review(text):
    if not text or not text.strip():
        return {}, pd.DataFrame(columns=["aspect", "text", "sentiment", "confidence"]), ""
    start = time.time()
    p = predict([text])[0]
    scores = {f"{EMOJI[l]} {l}": float(p[i]) for i, l in enumerate(LABELS)}

    aspects = find_aspects(text)
    rows = []
    if aspects:
        ap = predict([clause for _, clause in aspects])
        for (aspect, clause), probs in zip(aspects, ap):
            j = int(probs.argmax())
            rows.append({"aspect": aspect, "text": clause,
                         "sentiment": f"{EMOJI[LABELS[j]]} {LABELS[j]}", "confidence": round(float(probs[j]), 3)})
    aspect_df = pd.DataFrame(rows, columns=["aspect", "text", "sentiment", "confidence"])
    return scores, aspect_df, f"⏱️ {time.time() - start:.2f} s on CPU"


# ---------------- bulk CSV ----------------
def pick_text_column(df):
    for c in df.columns:
        if str(c).strip().lower() in {"text", "review", "reviews", "comment", "comments", "content", "review_text"}:
            return c
    text_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
    if not text_cols:
        raise gr.Error("No text column found. Name your review column 'text' or 'review'.")
    return max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())


def analyse_csv(file):
    if file is None:
        raise gr.Error("Please upload a CSV file first.")
    start = time.time()
    df = pd.read_csv(file, encoding_errors="replace")
    col = pick_text_column(df)
    df = df.dropna(subset=[col])
    note = ""
    if len(df) > MAX_BULK_ROWS:
        note = f" (first {MAX_BULK_ROWS:,} of {len(df):,} rows analysed)"
        df = df.head(MAX_BULK_ROWS)
    texts = df[col].astype(str).tolist()

    probs = predict(texts)
    df["sentiment"] = [LABELS[i] for i in probs.argmax(1)]
    df["confidence"] = probs.max(1).round(3)

    counts = (df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
              .rename_axis("sentiment").reset_index(name="reviews"))
    total = len(df)
    summary = (f"**{total:,} reviews analysed** from column `{col}`{note} in {time.time() - start:.1f} s\n\n" +
               "  ·  ".join(f"{EMOJI[r.sentiment]} {r.sentiment}: **{r.reviews}** ({r.reviews / total:.0%})"
                            for r in counts.itertuples()))

    kw = ctfidf_keywords(texts, df["sentiment"], top_n=6)
    kw_df = pd.DataFrame([{"sentiment": f"{EMOJI[s]} {s}", "top keywords": ", ".join(w for w, _ in words) or "-"}
                          for s, words in kw.items()])

    out_path = Path(tempfile.gettempdir()) / "reviewradar_predictions.csv"
    df.to_csv(out_path, index=False)
    return summary, counts, kw_df, str(out_path)


# ---------------- UI ----------------
EXAMPLES = [
    "Product bohat acha hai, quality zabardast aur delivery bhi time pe hui!",
    "Bilkul bakwaas cheez hai, paise zaya ho gaye. Kabhi mat lena.",
    "Quality achi hai lekin delivery bohat late thi.",
    "The phone works fine but the battery could be better.",
    "Terrible packaging, the item arrived broken and support never replied.",
    "Absolutely love it, great value for money and arrived early!",
    "Theek hai, jitni price hai utna hi maal hai.",
]

with gr.Blocks(title="ReviewRadar") as demo:
    gr.Markdown(
        "# 📡 ReviewRadar\n"
        "Sentiment analysis for customer reviews in **English and Roman Urdu**, using a fine-tuned "
        "XLM-RoBERTa model. Paste one review, or upload a CSV to analyse many at once.")

    with gr.Tab("Single review"):
        with gr.Row():
            with gr.Column():
                review = gr.Textbox(label="Review", lines=4,
                                    placeholder="e.g. Delivery late thi lekin product acha hai")
                btn = gr.Button("Analyse", variant="primary")
                gr.Examples(EXAMPLES, inputs=review)
            with gr.Column():
                label_out = gr.Label(label="Sentiment", num_top_classes=3)
                aspect_out = gr.Dataframe(label="Aspects mentioned (price / delivery / quality)",
                                          headers=["aspect", "text", "sentiment", "confidence"],
                                          interactive=False, wrap=True)
                timing = gr.Markdown()
        btn.click(analyse_review, review, [label_out, aspect_out, timing])
        review.submit(analyse_review, review, [label_out, aspect_out, timing])

    with gr.Tab("Bulk CSV"):
        gr.Markdown("Upload a CSV with one review per row. The review column is detected automatically "
                    f"(name it `text` or `review` to be safe). Up to {MAX_BULK_ROWS:,} rows.")
        with gr.Row():
            csv_in = gr.File(label="Reviews CSV", file_types=[".csv"])
            csv_btn = gr.Button("Analyse CSV", variant="primary")
        gr.Examples([["examples/sample_reviews.csv"]], inputs=csv_in, label="Try the sample file")
        summary_out = gr.Markdown()
        with gr.Row():
            dist_out = gr.BarPlot(x="sentiment", y="reviews", title="Sentiment distribution",
                                  color="sentiment", sort=LABELS, y_lim=[0, None],
                                  color_map={"negative": "#d9534f", "neutral": "#9e9e9e",
                                             "positive": "#5cb85c"})
            kw_out = gr.Dataframe(label="Top keywords per sentiment", interactive=False, wrap=True)
        file_out = gr.File(label="Download predictions")
        csv_btn.click(analyse_csv, csv_in, [summary_out, dist_out, kw_out, file_out])

    gr.Markdown("Model: [fateemah26/reviewradar-sentiment](https://huggingface.co/fateemah26/reviewradar-sentiment) · "
                "Code: [GitHub](https://github.com/khatabfatima26/Week-5-ReviewRadar)")

if __name__ == "__main__":
    demo.launch()
