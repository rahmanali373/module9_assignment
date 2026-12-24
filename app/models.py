"""Three model versions for support-ticket classification (all local, no API keys)."""
import csv
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

TRAIN_PATH = Path(__file__).resolve().parent.parent / "data" / "train.csv"

KEYWORDS = {
    "billing": ["charge", "refund", "invoice", "payment"],
    "technical": ["crash", "error", "slow", "bug"],
    "account": ["password", "login", "account"],
}


def load_train():
    with open(TRAIN_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["label"] for r in rows]


def keyword_model(text: str) -> str:
    """1.0.0 baseline: keyword rules."""
    lowered = text.lower()
    for label, words in KEYWORDS.items():
        if any(w in lowered for w in words):
            return label
    return "general"


@lru_cache(maxsize=1)
def _pipeline():
    texts, labels = load_train()
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
        LogisticRegression(C=10, max_iter=1000, random_state=42),
    )
    return model.fit(texts, labels)


def tfidf_model(text: str) -> str:
    """1.1.0 candidate: character TF-IDF + logistic regression."""
    return str(_pipeline().predict([text])[0])


def faulty_model(text: str) -> str:
    """2.0.0 deliberately bad candidate, used to prove the gate blocks it."""
    return "billing" if "a" in text.lower() else "general"


MODELS = {"1.0.0": keyword_model, "1.1.0": tfidf_model, "2.0.0": faulty_model}
PARAMS = {
    "1.0.0": {"type": "keyword_rules"},
    "1.1.0": {"type": "tfidf_logreg", "analyzer": "char_wb", "ngram": "3-5", "C": 10, "seed": 42},
    "2.0.0": {"type": "faulty_rule"},
}
