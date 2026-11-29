# 📡 ReviewRadar: Roman Urdu & English Sentiment Analyzer

**Week 5 Project: NLP with Transformers (Machine Learning Internship)**

| | |
|---|---|
| 🚀 **Live demo** | https://reviewradar-sentiment.streamlit.app |
| 🤗 **Model on the Hub** | https://huggingface.co/fateemah26/reviewradar-sentiment |
| 💻 **Code** | https://github.com/khatabfatima26/Week-5-ReviewRadar |

## Problem
Pakistani brands receive thousands of reviews and comments in **English and Roman Urdu**
(Urdu written in Latin letters, e.g. *"delivery late thi lekin product acha hai"*) and cannot read them all.
ReviewRadar labels each review as **positive / neutral / negative** with a confidence score. For a whole
CSV of reviews, it shows the sentiment distribution and the top keywords for each sentiment.

## Results
Test set: 2,544 reviews (1,944 Roman Urdu + 600 English). Every model is evaluated on exactly the same rows.

| Model | Accuracy | **Macro F1** | Macro F1 (English) | Macro F1 (Roman Urdu) |
|---|:-:|:-:|:-:|:-:|
| TF-IDF + Logistic Regression (baseline) | 0.637 | **0.637** | 0.625 | 0.633 |
| Multilingual DistilBERT, fine-tuned | 0.649 | **0.647** | 0.665 | 0.635 |
| ✅ **XLM-RoBERTa (twitter-sentiment), fine-tuned (final)** | **0.679** | **0.677** | **0.692** | **0.666** |

| Per-class F1 | Negative | Neutral | Positive |
|---|:-:|:-:|:-:|
| TF-IDF + Logistic Regression (baseline) | 0.608 | 0.629 | 0.676 |
| Multilingual DistilBERT, fine-tuned | 0.609 | 0.660 | 0.673 |
| ✅ XLM-RoBERTa, fine-tuned (final) | **0.644** | **0.681** | **0.707** |

The final transformer beats the TF-IDF baseline by **+0.040 macro F1**. It is better on every class and in
both languages. Its biggest gain is on reviews with negation (*nahi / not*): see the error analysis below.

![Confusion matrices](results/confusion_matrices.png)

## Screenshots
Screenshots of the live Streamlit app.

**Single review:** sentiment with confidence. Mixed reviews are also split into aspects (bonus feature):

![Single review](results/screenshots/app_single.png)

**Bulk CSV:** sentiment distribution, top keywords per sentiment, and a downloadable predictions file:

![Bulk CSV](results/screenshots/app_bulk.png)

## Dataset
| Source | Language | Rows (after cleaning) | Labels |
|---|---|---|---|
| [UCI Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set) | Roman Urdu | 19,435 | Positive / Negative / Neutral |
| [Amazon reviews, English](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) | English | 5,998 (balanced sample) | 1–2 ★ negative · 3 ★ neutral · 4–5 ★ positive |

**Cleaning** (`src/preprocess.py`, `src/build_dataset.py`):
- lower-casing, removing URLs and @mentions, and shortening repeated letters (*"sooooo"* → *"soo"*)
- **Roman Urdu spelling normalisation**: 64 common variants are mapped to one form (*nhi / nai / nahin → nahi*, *bht / bhot / bahut → bohat*, *hy → hai*, …). Only clearly Roman Urdu spellings are mapped, so English words like *he* or *bat* stay unchanged.
- fixing a label typo in the source (*"Neative"*), and removing duplicates, texts with conflicting labels and texts under 3 characters
- an 80 / 10 / 10 train / validation / test split, stratified by language **and** label

## Approach
1. **Baseline:** TF-IDF on word unigrams and bigrams + Logistic Regression (balanced class weights, `C` tuned on the validation set).
2. **Transformers (Hugging Face `Trainer`):**
   - *Multilingual DistilBERT*, fine-tuned from the general pre-trained checkpoint (2 epochs, lr 5e-5).
   - *Final:* [`cardiffnlp/twitter-xlm-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment), an XLM-RoBERTa model already trained on multilingual tweet sentiment, fine-tuned further on our reviews (2 epochs, lr 2e-5, effective batch 32). This is **transfer learning**: it starts from a model that already understands sentiment.
   - Training ran on a **laptop CPU** (no GPU). XLM-R's 250k-token embedding layer was frozen (86M of 278M parameters trained) so that it fits in 7 GB of RAM.
   - The best epoch was chosen by validation macro F1. The model is published in fp16 (half the download size, same test score).
3. **Keywords per sentiment:** class-based TF-IDF (c-TF-IDF, the keyword method used inside BERTopic) with English + Roman Urdu stop words. It needs no extra model, so it is fast on CPU.
4. **Aspect-based sentiment (bonus):** an English + Roman Urdu keyword list for **price, delivery and quality**. The review is split into clauses (at *but / lekin / magar*, commas, …) and each clause that mentions an aspect is classified separately.

## Error analysis (summary)
Full analysis with outputs: [`notebooks/02_error_analysis.ipynb`](notebooks/02_error_analysis.ipynb)
- **81% of errors involve the neutral class.** Only 19% are positive ↔ negative swaps.
- **Negation is where the transformer helps most:** on reviews with *nahi / not / never*, Roman Urdu accuracy goes from 0.531 (baseline) to 0.632, and English from 0.579 to 0.672.
- **Many confident mistakes are label noise or off-topic text.** The UCI Roman Urdu data is social-media comments (politics, religion, sport), not product reviews.
- **Sarcasm is not handled:** all 4 sarcastic test sentences were predicted *positive*.
- **Mixed reviews** get one overall label (usually neutral), but the **aspect view** separates them correctly: *"Quality achi hai lekin delivery bohat late thi"* → quality positive, delivery negative.

EDA (class balance, review length, spelling variants, keywords): [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

## Project structure
```
Week-5-ReviewRadar/
├── streamlit_app.py              # live demo (Streamlit Community Cloud): single review + bulk CSV
├── app.py                        # same app built with Gradio (runs locally)
├── publish.py                    # uploads the model + model card to the Hugging Face Hub
├── requirements.txt              # app dependencies (pinned)
├── requirements-train.txt        # + training / notebook dependencies
├── src/
│   ├── preprocess.py             # cleaning + Roman Urdu spelling normalisation
│   ├── build_dataset.py          # download, clean, combine and split the data
│   ├── train_baseline.py         # TF-IDF + Logistic Regression
│   ├── train_transformer.py      # Hugging Face Trainer fine-tuning
│   ├── evaluate.py               # comparison tables + confusion matrices
│   ├── insights.py               # c-TF-IDF keywords + aspect detection
│   └── make_model_card.py        # writes the Hub model card from the metrics
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_error_analysis.ipynb
├── data/
│   ├── raw/roman_urdu_uci.csv
│   └── processed/{train,val,test}.csv
├── models/
│   └── baseline.joblib           # (the transformer lives on the Hugging Face Hub)
├── results/                      # metrics.json, comparison.md, predictions, plots, screenshots
└── examples/sample_reviews.csv   # sample file for the bulk mode
```

## How to run
Requires **Python 3.12+**.
```bash
git clone https://github.com/khatabfatima26/Week-5-ReviewRadar.git
cd Week-5-ReviewRadar
python -m venv venv
venv\Scripts\activate             # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

streamlit run streamlit_app.py    # Streamlit version (the deployed demo)
python app.py                     # Gradio version, opens http://127.0.0.1:7860
```
Both apps download the fine-tuned model from the Hugging Face Hub the first time they run.

**Reproduce the training:**
```bash
pip install -r requirements-train.txt
python src/build_dataset.py       # data/processed/*.csv
python src/train_baseline.py      # TF-IDF baseline
python src/train_transformer.py   # final XLM-R model (~1 h on CPU, minutes on a Colab GPU)
python src/train_transformer.py --base_model distilbert/distilbert-base-multilingual-cased \
       --output_name distilbert --lr 5e-5 --no_freeze_embeddings      # comparison model
python src/evaluate.py            # results/comparison.md + confusion matrices
python src/make_model_card.py     # model card for the Hub
python publish.py                 # upload model + model card (needs a Hugging Face write token)
```

## Limitations
- The Roman Urdu training data is **social-media comments, not product reviews**, so accuracy on Daraz-style Roman Urdu reviews may be lower than the test score.
- **Neutral** is the hardest class, and some source labels are noisy.
- **Sarcasm** is not detected, and mixed reviews get one overall label (the aspect view helps).
- Urdu script and other languages were not in the training data.
- 3-star English reviews are often mixed, so mapping them to "neutral" is noisy.
- The free Streamlit Cloud app goes to sleep after a period without visitors; waking it and loading the model takes about a minute.

## Deployment
The model and model card are on the **Hugging Face Hub**. The demo runs on **Streamlit Community Cloud**, because hosting Gradio apps on free Hugging Face Spaces now requires a PRO subscription. The Gradio version (`app.py`) is kept and runs locally.

More detail, including bias risks, is in the [model card](https://huggingface.co/fateemah26/reviewradar-sentiment).
