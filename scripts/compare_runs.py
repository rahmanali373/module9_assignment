from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
runs = mlflow.search_runs(experiment_names=["ticket-classifier"])
columns = ["params.version", "params.type", "metrics.accuracy", "metrics.macro_f1",
           "metrics.p95_ms", "tags.gate"]
table = runs[columns].sort_values("params.version").to_string(index=False)
(ROOT / "reports" / "mlflow_comparison.txt").write_text(table + "\n")
print(table)
