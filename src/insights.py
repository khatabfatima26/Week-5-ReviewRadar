"""Keyword extraction per sentiment and simple aspect detection.

Keywords use class-based TF-IDF (c-TF-IDF), the keyword-scoring method behind
BERTopic: all reviews of one sentiment are treated as one document, so a word
scores high when it is frequent in that sentiment but rare in the others.
This needs no extra model, so it stays fast on a CPU-only Space.

Aspects (bonus): a small English + Roman Urdu keyword list for price, delivery
and quality. The review is split into clauses and each clause that mentions an
aspect is classified separately, so "quality achi hai lekin delivery late thi"
gives quality = positive and delivery = negative.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

try:                                    # works both as `src.insights` and from inside src/
    from preprocess import ROMAN_URDU_STOPWORDS, tokens
except ImportError:
    from src.preprocess import ROMAN_URDU_STOPWORDS, tokens

STOPWORDS = set(ENGLISH_STOP_WORDS) | ROMAN_URDU_STOPWORDS | {
    "product", "item", "order", "bought", "buy", "just", "really", "got", "use", "used", "like",
    "did", "does", "don", "didn", "doesn", "ve", "ll", "im", "amazon", "daraz",
    "lekin", "magar", "bilkul", "bohat", "very", "thora", "zaroor", "karna", "karunga", "karungi", "ho", "gaye", "gaya"}


def ctfidf_keywords(texts, labels, top_n=8):
    """Return {label: [(word, score), ...]} using class-based TF-IDF."""
    texts, labels = list(texts), np.asarray(list(labels))
    classes = [c for c in ("negative", "neutral", "positive") if (labels == c).any()]
    if not classes:
        return {}
    docs = [" ".join(t for i, t in enumerate(texts) if labels[i] == c) for c in classes]
    vec = CountVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False,
                          stop_words=list(STOPWORDS), ngram_range=(1, 1), min_df=1)
    try:
        counts = vec.fit_transform(docs).toarray().astype(float)
    except ValueError:                  # nothing left after stop-word removal
        return {c: [] for c in classes}
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    avg_words = counts.sum() / len(classes)
    idf = np.log(1 + avg_words / np.maximum(counts.sum(axis=0), 1))
    scores = tf * idf
    vocab = np.array(vec.get_feature_names_out())
    min_count = 2 if len(texts) >= 100 else 1      # small files: allow words seen once
    out = {}
    for i, c in enumerate(classes):
        order = [j for j in np.argsort(-scores[i]) if counts[i, j] >= min_count]
        out[c] = [(vocab[j], round(float(scores[i, j]), 4)) for j in order[:top_n]]
    return out


ASPECTS = {
    "price": {"price", "prices", "priced", "cost", "costly", "expensive", "cheap", "cheaper", "money",
              "worth", "value", "rupees", "rs", "mehnga", "mehenga", "mehngi", "mehangi", "mehnge",
              "sasta", "sasti", "saste", "qeemat", "keemat", "qimat", "paisa", "paise", "paison"},
    "delivery": {"delivery", "deliver", "delivered", "shipping", "shipped", "ship", "courier", "arrived",
                 "arrive", "late", "delay", "delayed", "parcel", "packing", "packaging", "package",
                 "rider", "dispatch", "der", "jaldi", "pohancha", "pohanchi", "mila", "mili"},
    "quality": {"quality", "material", "fabric", "stitching", "durable", "broke", "broken", "fake",
                "original", "defective", "damaged", "damage", "sturdy", "flimsy", "kapra", "kapda",
                "maal", "mal", "tikau", "toot", "toota", "tooti", "kharab", "build"},
}
CLAUSE_SPLIT = re.compile(r"[.!?;,\n]+|\b(?:but|however|although|lekin|magar|par|pr)\b")


def find_aspects(text):
    """Return [(aspect, clause), ...] for clauses that mention price / delivery / quality."""
    found = []
    for clause in CLAUSE_SPLIT.split(str(text).lower()):
        if not clause or not clause.strip():
            continue
        words = set(re.findall(r"[a-z]+", clause))
        for aspect, keys in ASPECTS.items():
            if words & keys:
                found.append((aspect, clause.strip()))
    return found
