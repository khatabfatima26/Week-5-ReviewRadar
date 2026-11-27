"""Compare the TF-IDF baseline and the fine-tuned transformer on the same test set.

Reads results/*_test_predictions.csv and writes:
  results/metrics.json          all numbers
  results/comparison.md         markdown tables (copied into the README)
  results/confusion_matrices.png

Run from the repo root:  python src/evaluate.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LABELS = ["negative", "neutral", "positive"]
MODELS = {"baseline": "TF-IDF + Logistic Regression (baseline)",
          "distilbert": "Multilingual DistilBERT, fine-tuned",
          "transformer": "XLM-RoBERTa (twitter-sentiment), fine-tuned - final"}


def scores(df):
    p, r, f, _ = precision_recall_fscore_support(df["label"], df["pred"], labels=LABELS, zero_division=0)
    return {
        "accuracy": round(accuracy_score(df["label"], df["pred"]), 3),
        "macro_f1": round(f1_score(df["label"], df["pred"], labels=LABELS, average="macro"), 3),
        "per_class": {l: {"precision": round(p[i], 3), "recall": round(r[i], 3), "f1": round(f[i], 3)}
                      for i, l in enumerate(LABELS)},
    }


def main():
    preds = {k: pd.read_csv(RESULTS / f"{k}_test_predictions.csv") for k in MODELS}
    metrics = {}
    for key, df in preds.items():
        metrics[key] = {"overall": scores(df),
                        "by_language": {lang: scores(g) for lang, g in df.groupby("language")}}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- markdown tables ----
    n = len(preds["baseline"])
    lines = [f"Test set: {n:,} reviews (the same rows for every model).", "",
             "| Model | Accuracy | Macro F1 | Macro F1 (English) | Macro F1 (Roman Urdu) |",
             "|---|:-:|:-:|:-:|:-:|"]
    for key, name in MODELS.items():
        m = metrics[key]
        lines.append(f"| {name} | {m['overall']['accuracy']:.3f} | **{m['overall']['macro_f1']:.3f}** | "
                     f"{m['by_language']['english']['macro_f1']:.3f} | {m['by_language']['roman_urdu']['macro_f1']:.3f} |")
    lines += ["", "Per-class F1:", "", "| Model | Negative | Neutral | Positive |", "|---|:-:|:-:|:-:|"]
    for key, name in MODELS.items():
        pc = metrics[key]["overall"]["per_class"]
        lines.append(f"| {name} | " + " | ".join(f"{pc[l]['f1']:.3f}" for l in LABELS) + " |")
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- confusion matrices ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (key, name) in zip(axes, MODELS.items()):
        cm = confusion_matrix(preds[key]["label"], preds[key]["pred"], labels=LABELS)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=LABELS, yticklabels=LABELS)
        ax.set_title(f"{name.split(',')[0].split(' (')[0]}\nmacro F1 = {metrics[key]['overall']['macro_f1']:.3f}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrices.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
