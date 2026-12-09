# Neurova AI - Multilingual Sentiment Analysis (Classical NLP)

A complete multilingual NLP pipeline built **only with classical NLP techniques** (no Transformers, no deep learning):

1. **Language detection**: is the text Arabic or English?
2. **Routing**: the text is sent to the matching sentiment model.
3. **Sentiment classification**: Arabic (Positive / Negative / Neutral) or English (Positive / Negative).

The app shows exactly three outputs: **User Text**, **Language**, **Sentiment Classification**.

- **Mixed Arabic/English text:** if the minority language is at least 20% of the letters, the Language field shows the main language with the percentages, for example `Arabic (mixed text: 54% Arabic / 46% English)`. The text is routed to the sentiment model of the main language.
- **Emoji-only text:** it has no language, so the Language field shows `None (emoji only)`. Each emoji is converted to a word token and scored by the Arabic model, the only model that saw emojis in training.

## Pipeline

```
User text -> Language classifier -> Arabic sentiment model  -> Output
                                 -> English sentiment model -> Output
```

| Model | Features | Classifier | Test result |
|---|---|---|---|
| Language classifier | TF-IDF, character n-grams (1-3) | Logistic Regression | 99.95% accuracy (hand-written short and mixed texts were also checked) |
| Arabic sentiment | TF-IDF, word (1-2) + character (2-5) n-grams | Linear SVM (`C=0.05`, balanced classes) | macro-F1 = 0.646 |
| English sentiment | TF-IDF, word (1-2) n-grams | Logistic Regression (`C=10`) | accuracy = 89.3% |

## Preprocessing (`Preprocessing_pipeline.py`)

- **English:** HTML / URL removal, emoji to a single word token, repeated-letter reduction, tokenization, POS tagging, POS-aware lemmatization, stopword / punctuation / number removal (negation words are kept).
- **Arabic:** Unicode (NFKC) normalization, emoji to a single word token, diacritics and tatweel removal, letter normalization, repeated-letter reduction, stopword removal (negation words are kept). ISRI stemming is optional and was **not** used: it scored lower (macro-F1 0.611 vs 0.625).
- **Language detection:** light cleaning only.

## Data

Both datasets are from Kaggle and are downloaded by the notebooks (not stored in this repo):

- Arabic: `mohamedramadan2040/arabic-customer-reviews`
- English: `mwallerphunware/imbd-movie-reviews-for-binary-sentiment-analysis`

Cleaning steps: null removal, removal of duplicated texts and of texts with conflicting labels, Unicode normalization, and removal of English / emoji-only / noise rows from the Arabic data.

## Project files

| File | Purpose |
|---|---|
| `Preprocessing_pipeline.py` | All preprocessing functions |
| `English_model.py`, `Arabic_model.py` | Load a model and predict sentiment |
| `main.py` | Language detection + routing (run it for a command-line demo) |
| `app.py` | Streamlit web app |
| `Training_language_classifier.ipynb`, `Training_arabic_model.ipynb`, `Training_english_model.ipynb` | Training notebooks (run the Arabic and English ones first) |
| `*_weights.pkl` | Trained scikit-learn pipelines |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use the **same scikit-learn version** that trained the models (see `requirements.txt`), otherwise loading the `.pkl` files fails.

## Limitations

- Arabic `Neutral` is weak (F1 about 0.22): it is only ~5% of the data and hard to separate even for humans.
- Very short English texts (for example `ok`) can be misclassified, because the model was trained on long movie reviews.
- Mixed Arabic/English texts are scored by the model of the main language only; words of the other language are ignored by that model.
- Emoji-only texts: 91.3% accuracy on held-out emoji-only reviews (86% for always answering Positive), but only 54% recall for Negative, and some emojis are misread (for example the broken heart).
- Arabizi (Arabic written with Latin letters) is detected as English.
