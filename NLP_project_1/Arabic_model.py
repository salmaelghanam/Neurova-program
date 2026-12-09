
import os
import pickle

from Preprocessing_pipeline import preprocess_arabic

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Arabic_model_weights.pkl")
_model = None


def _load():
    global _model
    if _model is None:
        with open(_PATH, "rb") as f:
            _model = pickle.load(f)
    return _model


def predict_sentiment(text):
    """Return 'Positive', 'Negative' or 'Neutral'; 'Unknown' if nothing usable is left after preprocessing."""
    clean = preprocess_arabic(text)
    if not clean:
        return "Unknown"
    return str(_load().predict([clean])[0]).capitalize()
