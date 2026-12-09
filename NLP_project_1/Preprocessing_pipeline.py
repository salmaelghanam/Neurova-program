import re
import string
import unicodedata

import emoji
import nltk
from nltk import word_tokenize, pos_tag, WordNetLemmatizer
from nltk.corpus import stopwords, wordnet
from nltk.stem.isri import ISRIStemmer

for _pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4",
             "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(_pkg, quiet=True)

# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------
URL_RE = re.compile(r"http\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
SKIN_TONE_RE = re.compile(r"[\U0001F3FB-\U0001F3FF\uFE0F\u200d]")
AR_DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
NON_AR_RE = re.compile(r"[^\u0621-\u064A\s]")
PUNCTUATION = set(string.punctuation)


def _basic_clean(text):
    """NFKC fixes Arabic presentation forms; then drop URLs and HTML tags."""
    text = unicodedata.normalize("NFKC", str(text))
    text = URL_RE.sub(" ", text)
    return HTML_RE.sub(" ", text)


def _emoji_to_words(text, lang):
    """Replace every emoji by ONE token made from its name in `lang`
    (e.g. thumbsdown). One token per emoji keeps words like 'down' from being
    removed as stopwords and lets TF-IDF tell different emojis apart."""
    text = SKIN_TONE_RE.sub("", text)

    def _name(chars, data):
        name = emoji.demojize(chars, language=lang).strip(":")
        return " " + name.replace("_", "").replace("-", "").replace(" ", "") + " "

    return emoji.replace_emoji(text, replace=_name)


# ------------------------------------------------------------------
# Language detection (light preprocessing: keep the raw characters)
# ------------------------------------------------------------------
def preprocess_for_langid(text):
    text = _basic_clean(text).lower()
    text = re.sub(r"[^\w\s]|\d|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------------
# English
# ------------------------------------------------------------------
_lemmatizer = WordNetLemmatizer()
_EN_NEGATIONS = {"no", "nor", "not", "never", "cannot", "nothing", "neither",
                 "don", "didn", "doesn", "isn", "wasn", "aren", "weren",
                 "couldn", "wouldn", "shouldn", "hasn", "haven", "hadn", "won"}
_EN_STOP = set(stopwords.words("english")) - _EN_NEGATIONS


def get_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_english(text):
    text = _basic_clean(text)
    text = _emoji_to_words(text, "en")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)          # goooood -> good
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    tokens = ["not" if t.lower() == "n't" else t for t in tokens]
    tags = pos_tag(tokens)

    new_tokens = [
        _lemmatizer.lemmatize(word.lower(), get_pos(tag))
        for word, tag in tags
        if word.lower() not in _EN_STOP
        and word not in PUNCTUATION
        and word.isalpha()
        and len(word) > 1
    ]
    return " ".join(new_tokens)


# ------------------------------------------------------------------
# Arabic
# ------------------------------------------------------------------
_stemmer = ISRIStemmer()


def normalize_arabic(text):
    text = AR_DIACRITICS_RE.sub("", text)
    text = text.replace("\u0640", "")                      # tatweel
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    return re.sub(r"(.)\1{2,}", r"\1", text)               # راااائع -> رائع


_AR_NEGATIONS = {"لا", "لم", "لن", "ليس", "غير", "ما", "مش", "بدون"}
_AR_STOP = ({normalize_arabic(w) for w in stopwords.words("arabic")}
            - {normalize_arabic(w) for w in _AR_NEGATIONS})


def preprocess_arabic(text, use_stem=False):
    text = _basic_clean(text)
    text = _emoji_to_words(text, "ar")
    text = normalize_arabic(text)
    text = NON_AR_RE.sub(" ", text)                        # drops Latin letters, digits, punctuation
    text = re.sub(r"\s+", " ", text).strip()

    tokens = [w for w in word_tokenize(text) if w not in _AR_STOP and len(w) > 1]
    if use_stem:
        tokens = [_stemmer.stem(w) for w in tokens]
    return " ".join(tokens)
