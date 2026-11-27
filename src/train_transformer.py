"""Fine-tune a transformer for 3-class sentiment (negative / neutral / positive).

Uses the Hugging Face Trainer API. The best epoch (by validation macro F1) is kept.

Final model (default): XLM-RoBERTa-base already trained on multilingual tweet sentiment
(cardiffnlp/twitter-xlm-roberta-base-sentiment), fine-tuned further on our reviews.
Its 250k-token embedding layer is frozen, which cuts memory enough to train on a laptop CPU
(about 1.5 hours; a few minutes on a Colab GPU).

    python src/train_transformer.py
        -> models/transformer/, results/transformer_test_predictions.csv

Comparison run (multilingual DistilBERT, trained from the general pre-trained model):

    python src/train_transformer.py --base_model distilbert/distilbert-base-multilingual-cased \
        --output_name distilbert --lr 5e-5 --no_freeze_embeddings
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
MAX_LEN = 128
SEED = 42


def to_dataset(df, tokenizer):
    ds = Dataset.from_pandas(df[["text"]].assign(label=df["label"].map(LABEL2ID)))
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN),
                  batched=True, remove_columns=["text"])


@torch.no_grad()
def predict_in_order(model, tokenizer, texts, batch_size=32):
    """Class probabilities for texts, returned in the same order as the input."""
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=MAX_LEN,
                        padding=True, return_tensors="pt").to(model.device)
        out.append(torch.softmax(model(**enc).logits, dim=-1).cpu())
    return torch.cat(out).numpy()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float((preds == labels).mean()),
            "macro_f1": float(f1_score(labels, preds, average="macro"))}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="cardiffnlp/twitter-xlm-roberta-base-sentiment")
    p.add_argument("--output_name", default="transformer")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2, help="effective batch = batch_size * grad_accum")
    p.add_argument("--no_freeze_embeddings", action="store_true",
                   help="also train the embedding layer (needs much more RAM for XLM-R)")
    return p.parse_args()


def main():
    a = parse_args()
    model_dir = ROOT / "models" / a.output_name
    train_df = pd.read_csv(DATA / "train.csv")
    val_df = pd.read_csv(DATA / "val.csv")
    test_df = pd.read_csv(DATA / "test.csv")

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.base_model, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    if not a.no_freeze_embeddings:
        for param in model.base_model.embeddings.parameters():
            param.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"base model: {a.base_model} | trainable parameters: {trainable / 1e6:.0f}M")

    args = TrainingArguments(
        output_dir=str(ROOT / "models" / "checkpoints"),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        per_device_eval_batch_size=32,
        learning_rate=a.lr,
        weight_decay=0.01,
        warmup_steps=0.1,              # 10% of steps as warmup
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        train_sampling_strategy="group_by_length",  # similar-length batches -> less padding, faster on CPU
        logging_steps=50,
        report_to="none",
        seed=SEED,
    )
    trainer = Trainer(model=model, args=args,
                      train_dataset=to_dataset(train_df, tokenizer),
                      eval_dataset=to_dataset(val_df, tokenizer),
                      processing_class=tokenizer,
                      data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=compute_metrics)
    trainer.train()

    # Save the best model + tokenizer
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    # Predict on the held-out test set (same rows the TF-IDF baseline is tested on).
    # Plain in-order loop: Trainer.predict may reorder rows when length-grouping is on.
    probs = predict_in_order(model, tokenizer, test_df["text"].tolist())
    RESULTS.mkdir(exist_ok=True)
    pred_df = test_df.assign(pred=[LABELS[i] for i in probs.argmax(1)],
                             confidence=probs.max(1).round(4),
                             **{f"p_{l}": probs[:, i].round(4) for i, l in enumerate(LABELS)})
    pred_df.to_csv(RESULTS / f"{a.output_name}_test_predictions.csv", index=False)
    print("test macro F1:", round(f1_score(test_df["label"], pred_df["pred"], average="macro"), 4))
    with open(RESULTS / f"{a.output_name}_train_log.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)


if __name__ == "__main__":
    main()
