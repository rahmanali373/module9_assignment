"""Simulate traffic, then measure error rate, P95 latency, alerts and input drift."""
import csv
import json
import os
import statistics
from pathlib import Path

from fastapi.testclient import TestClient

from app.models import load_train

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "requests.jsonl"
MAX_ERROR_RATE = 0.05
MAX_P95_MS = 200
MAX_UNKNOWN_WORD_RATE = 0.50
MAX_LENGTH_CHANGE = 0.50


def words(text: str) -> list:
    return [w.strip(".,!?'\"").lower() for w in text.split()]


def drift(texts: list) -> dict:
    train_texts, _ = load_train()
    vocabulary = {w for t in train_texts for w in words(t)}
    all_words = [w for t in texts for w in words(t)]
    unknown = sum(w not in vocabulary for w in all_words) / len(all_words)
    base_length = statistics.mean(len(t) for t in train_texts)
    change = abs(statistics.mean(len(t) for t in texts) - base_length) / base_length
    return {
        "unknown_word_rate": round(unknown, 3),
        "length_change": round(change, 3),
        "drift_detected": unknown > MAX_UNKNOWN_WORD_RATE or change > MAX_LENGTH_CHANGE,
    }


def main() -> None:
    os.environ["LOG_PATH"] = str(LOG)
    LOG.parent.mkdir(exist_ok=True)
    LOG.unlink(missing_ok=True)
    from app.main import app

    client = TestClient(app)
    with open(ROOT / "data" / "golden.csv", newline="", encoding="utf-8") as f:
        normal = [r["text"] for r in csv.DictReader(f)]
    # synthetic Roman Urdu messages: a new input style the model never saw
    shifted = [
        "mera paisa do dafa kat gaya hai meharbani karke wapas karein jaldi",
        "app bilkul nahi chal rahi jab bhi kholta hoon band ho jati hai bhai",
        "mujhe apna khata kholne mein masla aa raha hai code bhi nahi aata",
        "aap ka daftar kis waqt khulta hai aur kahan par hai zara batayein",
    ] * 4
    invalid = [{"text": ""}, {"text": "a"}, {}, {"wrong": "field"}, {"text": "x" * 1001}]

    for text in normal:
        client.post("/predict", json={"text": text})
    for text in shifted:
        client.post("/predict", json={"text": text})
    for body in invalid:  # fault injection to trigger the error-rate alert
        client.post("/predict", json=body)

    records = [json.loads(line) for line in LOG.read_text().splitlines()]
    latencies = sorted(r["latency_ms"] for r in records)
    error_rate = sum(r["status"] >= 400 for r in records) / len(records)
    p95 = latencies[int(0.95 * len(latencies)) - 1]
    normal_drift, shifted_drift = drift(normal), drift(shifted)

    alerts = []
    if error_rate > MAX_ERROR_RATE:
        alerts.append(f"ALERT high error rate: {error_rate:.1%} > {MAX_ERROR_RATE:.0%}")
    if p95 > MAX_P95_MS:
        alerts.append(f"ALERT high P95 latency: {p95} ms > {MAX_P95_MS} ms")
    if shifted_drift["drift_detected"]:
        alerts.append(f"ALERT input drift: unknown words {shifted_drift['unknown_word_rate']:.0%}")

    report = {
        "requests": len(records),
        "error_rate": round(error_rate, 4),
        "p95_latency_ms": p95,
        "drift_normal_batch": normal_drift,
        "drift_shifted_batch": shifted_drift,
        "alerts": alerts,
    }
    (ROOT / "reports" / "monitoring.json").write_text(json.dumps(report, indent=2))
    (ROOT / "reports" / "alerts.log").write_text("\n".join(alerts) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
