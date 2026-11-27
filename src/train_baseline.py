"""Classic baseline: TF-IDF (word unigrams + bigrams) + Logistic Regression.

The regularisation strength C is picked on the validation set, then the model is
evaluated on the same held-out test set as the transformer.

Run from the repo root:  python src/train_baseline.py
Output: models/baseline.joblib, results/baseline_test_predictions.csv
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
LABELS = ["negative", "neutral", "positive"]


def build(C):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced")),
    ])


def main():
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")

    # choose C on the validation set
    scores = {}
    for C in (0.5, 1, 2, 4, 8):
        model = build(C).fit(train["text"], train["label"])
        scores[C] = f1_score(val["label"], model.predict(val["text"]), average="macro")
        print(f"C={C}: validation macro F1 = {scores[C]:.3f}")
    best_C = max(scores, key=scores.get)
    print(f"best C = {best_C}")

    model = build(best_C).fit(train["text"], train["label"])
    joblib.dump(model, ROOT / "models" / "baseline.joblib")

    probs = model.predict_proba(test["text"])
    classes = list(model.classes_)
    pred = test.assign(pred=model.predict(test["text"]), confidence=probs.max(1).round(4),
                       **{f"p_{l}": probs[:, classes.index(l)].round(4) for l in LABELS})
    (ROOT / "results").mkdir(exist_ok=True)
    pred.to_csv(ROOT / "results" / "baseline_test_predictions.csv", index=False)
    print(f"test macro F1 = {f1_score(test['label'], pred['pred'], average='macro'):.3f}")


if __name__ == "__main__":
    main()
