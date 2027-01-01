import csv
import datetime
import json
import random
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.normalize import normalize_text

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

MAX_UNLABELED_NEG = 800


def _norm_pair(t: str, label: int):
    t = normalize_text(t).strip()
    return (t, label) if len(t) >= 10 else (None, None)


def load_data():
    texts, labels = [], []
    seen = set()

    def add(t, label):
        t, label = _norm_pair(t, label)
        if t and t not in seen:
            seen.add(t)
            texts.append(t)
            labels.append(label)

    seed_path = DATA_DIR / "seed_dataset.csv"
    with seed_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            add(row["text"], int(row["label"]))
    n_seed = len(texts)

    for ext_path in sorted(DATA_DIR.glob("external/*.json")):
        with ext_path.open(encoding="utf-8") as f:
            records = json.load(f)
        n_before = len(texts)
        for rec in records:
            add(str(rec["Text"]), int(rec["Label"]))
        print(f"[data] {ext_path.name}: {len(texts) - n_before} نمونه لیبل‌دار اضافه شد")

    for ext_path in sorted(DATA_DIR.glob("external/*.xlsx")):
        import pandas as pd

        df = pd.read_excel(ext_path, header=None, dtype=str)
        col = df.iloc[:, 0].dropna()
        raw = [str(t) for t in col.tolist() if isinstance(t, str)]
        raw = [normalize_text(t) for t in raw]
        raw = [t for t in raw if len(t) >= 10 and t not in seen]
        random.seed(42)
        random.shuffle(raw)
        raw = raw[:MAX_UNLABELED_NEG]
        seen.update(raw)
        texts.extend(raw)
        labels.extend([0] * len(raw))
        print(f"[data] {ext_path.name}: {len(raw)} نمونه سالم اضافه شد")

    return texts, labels, n_seed


def build_candidates():
    return {
        "char_ngram + LogisticRegression": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
                    ),
                ),
                ("clf", LogisticRegression(max_iter=2000, C=10, class_weight="balanced")),
            ]
        ),
        "char_ngram + NaiveBayes": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
                    ),
                ),
                ("clf", MultinomialNB()),
            ]
        ),
        "word_ngram + LogisticRegression": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                ),
                ("clf", LogisticRegression(max_iter=2000, C=10, class_weight="balanced")),
            ]
        ),
    }


def main():
    texts, labels, n_seed = load_data()
    print(f"[data] مجموع: {len(texts)} نمونه ({sum(labels)} کلاهبرداری، {len(labels) - sum(labels)} سالم)")
    print(f"[data] از seed: {n_seed}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, pipe in build_candidates().items():
        scores = cross_val_score(pipe, texts, labels, cv=cv, scoring="f1")
        results[name] = (float(scores.mean()), float(scores.std()))
        print(f"[cv] {name}: F1 = {scores.mean():.3f} ± {scores.std():.3f}")

    best_name = max(results, key=lambda k: results[k][0])
    print(f"[best] {best_name}")

    best = build_candidates()[best_name]

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    best.fit(X_tr, y_tr)
    y_pred = best.predict(X_te)
    print("[holdout] " + classification_report(y_te, y_pred, digits=3))

    best.fit(texts, labels)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best, MODELS_DIR / "model.joblib")
    meta = {
        "version": "0.2.1",
        "best_pipeline": best_name,
        "n_samples": len(texts),
        "n_scam": sum(labels),
        "cv_f1_mean": results[best_name][0],
        "cv_f1_std": results[best_name][1],
        "trained_at": datetime.datetime.now().isoformat(),
    }
    (MODELS_DIR / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[save] models/model.joblib ({best_name})")


if __name__ == "__main__":
    main()
