"""Build the combined English + Roman Urdu sentiment dataset.

Sources
- Roman Urdu: UCI "Roman Urdu Data Set" (data/raw/roman_urdu_uci.csv), ~20k comments
  labelled Positive / Negative / Neutral.
- English: Amazon product reviews (Hugging Face dataset "SetFit/amazon_reviews_multi_en").
  Star ratings are mapped to sentiment: 1-2 stars = negative, 3 = neutral, 4-5 = positive.

Output: data/processed/{train,val,test}.csv with columns text, label, language

Run from the repo root:  python src/build_dataset.py
"""
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from preprocess import normalise

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "roman_urdu_uci.csv"
OUT = ROOT / "data" / "processed"
SEED = 42
ENGLISH_PER_CLASS = 2000   # balanced English sample (keeps CPU training time reasonable)
LABELS = ["negative", "neutral", "positive"]


def load_roman_urdu():
    df = pd.read_csv(RAW, header=None, usecols=[0, 1], names=["text", "label"],
                     encoding="utf-8", on_bad_lines="skip")
    df["label"] = (df["label"].astype(str).str.strip().str.lower()
                   .replace({"neative": "negative"}))          # one typo in the source file
    df = df[df["label"].isin(LABELS)]
    df["language"] = "roman_urdu"
    return df


def load_english():
    ds = load_dataset("SetFit/amazon_reviews_multi_en", split="train")
    df = ds.to_pandas()[["text", "label"]]
    stars_to_label = {0: "negative", 1: "negative", 2: "neutral", 3: "positive", 4: "positive"}
    df["label"] = df["label"].map(stars_to_label)
    df = df.groupby("label").sample(n=ENGLISH_PER_CLASS, random_state=SEED)
    df["language"] = "english"
    return df


def clean(df):
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).map(normalise)
    df = df[df["text"].str.len() >= 3]                  # drop empty / 1-2 character comments
    # duplicates: keep a text once; drop texts that appear with conflicting labels
    conflicts = df.groupby("text")["label"].nunique()
    df = df[~df["text"].isin(conflicts[conflicts > 1].index)]
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def main():
    ru, en = load_roman_urdu(), load_english()
    print(f"raw rows -> roman urdu: {len(ru)}, english: {len(en)}")
    df = clean(pd.concat([ru, en], ignore_index=True))
    print(f"after cleaning: {len(df)} rows")
    print(pd.crosstab(df["language"], df["label"], margins=True))

    # 80 / 10 / 10 split, stratified by language AND label
    strata = df["language"] + "_" + df["label"]
    train, rest = train_test_split(df, test_size=0.2, random_state=SEED, stratify=strata)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED,
                                 stratify=rest["language"] + "_" + rest["label"])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["text", "label", "language"]].to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} rows")


if __name__ == "__main__":
    main()
