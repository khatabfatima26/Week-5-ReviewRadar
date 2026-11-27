Test set: 2,544 reviews (the same rows for every model).

| Model | Accuracy | Macro F1 | Macro F1 (English) | Macro F1 (Roman Urdu) |
|---|:-:|:-:|:-:|:-:|
| TF-IDF + Logistic Regression (baseline) | 0.637 | **0.637** | 0.625 | 0.633 |
| Multilingual DistilBERT, fine-tuned | 0.649 | **0.647** | 0.665 | 0.635 |
| XLM-RoBERTa (twitter-sentiment), fine-tuned - final | 0.679 | **0.677** | 0.692 | 0.666 |

Per-class F1:

| Model | Negative | Neutral | Positive |
|---|:-:|:-:|:-:|
| TF-IDF + Logistic Regression (baseline) | 0.608 | 0.629 | 0.676 |
| Multilingual DistilBERT, fine-tuned | 0.609 | 0.660 | 0.673 |
| XLM-RoBERTa (twitter-sentiment), fine-tuned - final | 0.644 | 0.681 | 0.707 |
