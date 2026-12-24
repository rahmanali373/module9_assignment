"""Evaluate a version on the golden set, log to MLflow, apply the release gate.

Exit code 0 = gate passed, 1 = blocked.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, f1_score

from app.models import MODELS, PARAMS

ROOT = Path(__file__).resolve().parent.parent


def sha(path: Path) -> str:
    # normalise line endings so the hash is the same on Windows and Linux
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def evaluate(version: str) -> dict:
    with open(ROOT / "data" / "golden.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    model = MODELS[version]
    model("warm up request")  # do not count one-time training as latency
    preds, times = [], []
    for row in rows:
        start = time.perf_counter()
        preds.append(model(row["text"]))
        times.append((time.perf_counter() - start) * 1000)
    truth = [r["label"] for r in rows]
    config = json.loads((ROOT / "gate_config.json").read_text())
    result = {
        "version": version,
        "cases": len(rows),
        "accuracy": round(accuracy_score(truth, preds), 4),
        "macro_f1": round(f1_score(truth, preds, average="macro", zero_division=0), 4),
        "p95_ms": round(sorted(times)[int(0.95 * len(times)) - 1], 3),
        "code_commit": git_commit(),
        "train_data_hash": sha(ROOT / "data" / "train.csv"),
        "golden_data_hash": sha(ROOT / "data" / "golden.csv"),
        "failures": [
            {"id": r["id"], "expected": r["label"], "got": p}
            for r, p in zip(rows, preds) if r["label"] != p
        ],
        "report": classification_report(truth, preds, zero_division=0),
    }
    result["passed"] = (
        result["accuracy"] >= config["min_accuracy"]
        and result["macro_f1"] >= config["min_macro_f1"]
        and result["p95_ms"] <= config["max_p95_ms"]
    )
    return result


def log_mlflow(result: dict, path: Path) -> None:
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("ticket-classifier")
    with mlflow.start_run(run_name=f"v{result['version']}"):
        mlflow.log_params(PARAMS[result["version"]])
        mlflow.log_params({k: result[k] for k in
                           ["version", "code_commit", "train_data_hash", "golden_data_hash"]})
        mlflow.log_metrics({k: result[k] for k in ["accuracy", "macro_f1", "p95_ms"]})
        mlflow.set_tag("gate", "passed" if result["passed"] else "blocked")
        mlflow.log_artifact(str(path))
        mlflow.log_artifact(str(ROOT / "data" / "golden.csv"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=MODELS)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.version)
    path = ROOT / "reports" / f"eval_{args.version}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    if not args.no_mlflow:
        log_mlflow(result, path)
    print(f"v{args.version}: accuracy={result['accuracy']} macro_f1={result['macro_f1']} "
          f"p95={result['p95_ms']}ms -> {'PASS' if result['passed'] else 'BLOCKED'}")
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
