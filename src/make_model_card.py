"""Write the Hugging Face model card (models/transformer/README.md) from results/metrics.json.

Run from the repo root after src/evaluate.py:  python src/make_model_card.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "results" / "metrics.json").read_text())
t = m["transformer"]
comparison = (ROOT / "results" / "comparison.md").read_text()

card = f"""---
language:
- en
- ur
library_name: transformers
pipeline_tag: text-classification
base_model: cardiffnlp/twitter-xlm-roberta-base-sentiment
tags:
- sentiment-analysis
- roman-urdu
- code-mixed
- reviews
metrics:
- f1
- accuracy
widget:
- text: "Product bohat acha hai, delivery bhi time pe hui"
- text: "Bilkul bakwaas cheez hai, paise zaya ho gaye"
- text: "The battery died after two days, very disappointed"
model-index:
- name: reviewradar-sentiment
  results:
  - task:
      type: text-classification
      name: Sentiment analysis
    dataset:
      name: UCI Roman Urdu + Amazon reviews (English), held-out test split
      type: custom
    metrics:
    - type: f1
      name: Macro F1 (test)
      value: {t['overall']['macro_f1']}
    - type: accuracy
      name: Accuracy (test)
      value: {t['overall']['accuracy']}
---

# ReviewRadar sentiment (English + Roman Urdu)

Fine-tuned [`cardiffnlp/twitter-xlm-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment)
(XLM-RoBERTa-base already trained on multilingual tweet sentiment) that labels a customer review
or comment as **negative**, **neutral** or **positive**.
It handles English and Roman Urdu (Urdu written in Latin letters, e.g. *"product bohat acha hai"*).

- **Demo:** https://reviewradar-sentiment.streamlit.app
- **Code:** https://github.com/khatabfatima26/Week-5-ReviewRadar

## How to use

```python
from transformers import pipeline
clf = pipeline("text-classification", model="fateemah26/reviewradar-sentiment")
clf("Quality achi hai lekin delivery late thi")
```

For best results, apply the same text normalisation as in training (`normalise()` in
[`src/preprocess.py`](https://github.com/khatabfatima26/Week-5-ReviewRadar/blob/main/src/preprocess.py)):
lower-casing, removing URLs and mentions, and mapping common Roman Urdu spelling variants
(e.g. *nhi / nai → nahi*, *bht → bohat*).

## Training data

| Source | Language | Rows used | Labels |
|---|---|---|---|
| [UCI Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set) | Roman Urdu | 19,435 after cleaning | Positive / Negative / Neutral (as given) |
| [Amazon reviews (English)](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) | English | 5,998 (balanced sample) | 1–2 stars = negative, 3 = neutral, 4–5 = positive |

Cleaning: lower-casing, URL and mention removal, Roman Urdu spelling normalisation, and removal of
duplicates, of texts with conflicting labels and of texts under 3 characters.
Split: 80 / 10 / 10 (train / validation / test), stratified by language and label.

## Training procedure

Hugging Face `Trainer` on CPU: 2 epochs, learning rate 2e-5, batch size 32, 10% warmup,
weight decay 0.01, max length 128 tokens. The 250k-token embedding layer was frozen (86M of 278M
parameters trained) so that training fits in 7 GB of RAM. The best epoch was chosen by validation macro F1.

## Evaluation

{comparison}
The baseline is TF-IDF (word 1–2 grams) + Logistic Regression with balanced class weights.
Multilingual DistilBERT fine-tuned from the general pre-trained checkpoint is shown for comparison.
All models are trained and tested on exactly the same split.

## Limitations

- **The Roman Urdu data is social-media comments, not product reviews.** It covers politics,
  religion, sport and entertainment, so accuracy on Daraz-style Roman Urdu product reviews may be lower than the test score.
- **Neutral is the hardest class.** Most errors are neutral confused with positive or negative,
  partly because the source labels for neutral are themselves inconsistent.
- **Sarcasm** (*"wah, 2 hafte mein delivery, bohat tez service"*) and **mixed reviews** (good quality
  but late delivery) get a single overall label. The demo's aspect view splits mixed reviews into clauses as a partial fix.
- **Urdu script and other languages** were not in the training data.
- 3-star English reviews are often genuinely mixed, so the "neutral" mapping is noisy.

## Bias and risks

- The Roman Urdu labels come from one public dataset with crowd-style labels. Label noise and the
  topics in that data (e.g. political and religious comments) can bias predictions for certain names, places or groups.
- Spelling, dialect and slang differ across regions. Users who write differently from the training data may get worse predictions.
- Do not use this model alone for decisions about individual people (e.g. moderation or customer bans).
  Use it to summarise large volumes of feedback, with a human reviewing important cases.
"""
out = ROOT / "models" / "transformer" / "README.md"
out.write_text(card)
print("wrote", out)
