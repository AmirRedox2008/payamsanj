import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "metadata.json"

_model = None
_meta = None

SCAM_THRESHOLD = 0.85
SUSPICIOUS_THRESHOLD = 0.50


def get_model():
    global _model, _meta
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        if META_PATH.exists():
            _meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return _model


def get_meta() -> dict:
    get_model()
    return _meta or {}


def score_text(text: str) -> float:
    model = get_model()
    from src.normalize import normalize_text

    proba = model.predict_proba([normalize_text(text)])[0]
    classes = list(model.classes_)
    idx = classes.index(1) if 1 in classes else -1
    return float(proba[idx])


def explain_text(text: str, k: int = 6) -> list[dict]:
    model = get_model()
    from src.normalize import normalize_text

    norm = normalize_text(text)
    vec = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    x = vec.transform([norm])

    import numpy as np

    idx1 = list(clf.classes_).index(1)
    coef = clf.coef_[idx1] if clf.coef_.shape[0] > 1 else clf.coef_[0]
    contrib = np.asarray(x.multiply(coef).todense()).ravel()
    if contrib.size == 0:
        return []

    feature_names = vec.get_feature_names_out()
    order = np.argsort(contrib)[::-1][:k]
    signals = [
        {
            "feature": str(feature_names[i]),
            "weight": round(float(contrib[i]), 3),
        }
        for i in order
        if contrib[i] > 0
    ]
    return signals


def verdict_for(score: float) -> str:
    if score >= SCAM_THRESHOLD:
        return "scam"
    if score >= SUSPICIOUS_THRESHOLD:
        return "suspicious"
    return "safe"
