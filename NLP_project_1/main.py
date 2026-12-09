
import os
import pickle
import re
import unicodedata

import emoji

from Preprocessing_pipeline import preprocess_for_langid
import English_model
import Arabic_model

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Language_classifier_weights.pkl")
_lang_model = None

AR_LETTERS = re.compile(r"[\u0621-\u064A]")
EN_LETTERS = re.compile(r"[A-Za-z]")
MIX_THRESHOLD = 0.20   # the minority language must be at least 20% of the letters


def _load_model():
    global _lang_model
    if _lang_model is None:
        with open(_PATH, "rb") as f:
            _lang_model = pickle.load(f)
    return _lang_model


def script_shares(text):
    text = unicodedata.normalize("NFKC", str(text))
    ar = len(AR_LETTERS.findall(text))
    en = len(EN_LETTERS.findall(text))
    if ar + en == 0:
        return None
    return ar / (ar + en), en / (ar + en)


def detect_language_detailed(text):
    clean = preprocess_for_langid(text)
    shares = script_shares(text)
    if not clean or shares is None:
        return {"language": "Unknown", "mixed": False, "arabic_pct": None, "english_pct": None}
    ar_pct = round(shares[0] * 100)
    en_pct = 100 - ar_pct
    if min(shares) >= MIX_THRESHOLD:
        language = "Arabic" if shares[0] >= shares[1] else "English"
        return {"language": language, "mixed": True, "arabic_pct": ar_pct, "english_pct": en_pct}
    return {"language": str(_load_model().predict([clean])[0]), "mixed": False,
            "arabic_pct": ar_pct, "english_pct": en_pct}


def format_language(res):
    if res["language"] == "Unknown":
        return "Unknown"
    if res["mixed"]:
        return f'{res["language"]} (mixed text: {res["arabic_pct"]}% Arabic / {res["english_pct"]}% English)'
    return res["language"]


def detect_language(text):
    return detect_language_detailed(text)["language"]


def analyze(text):
    """Stage 1: detect the language. Stage 2: route to the sentiment model of the main language.
    Emoji-only text has no language: its emojis are turned into words and scored by the Arabic model."""
    res = detect_language_detailed(text)
    language = format_language(res)
    if res["language"] == "Arabic":
        sentiment = Arabic_model.predict_sentiment(text)
    elif res["language"] == "English":
        sentiment = English_model.predict_sentiment(text)
    elif emoji.emoji_count(str(text)) > 0:
        language = "None (emoji only)"
        sentiment = Arabic_model.predict_sentiment(text)
    else:
        sentiment = "Unknown"
    return {"User Text": text, "Language": language, "Sentiment Classification": sentiment}


def show(text):
    result = analyze(text)
    for key, value in result.items():
        print(f"{key}: {value}")
    return result


if __name__ == "__main__":
    show(input("Enter your text: "))
