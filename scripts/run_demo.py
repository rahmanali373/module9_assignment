"""Run the whole assignment flow and save the console output as evidence."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = [
    "pytest -v",
    "scripts.evaluate 1.0.0",
    "scripts.evaluate 1.1.0",
    "scripts.evaluate 2.0.0",
    "scripts.compare_runs",
    "scripts.release deploy 1.1.0",
    "scripts.release check",
    "scripts.release deploy 2.0.0",
    "scripts.release deploy 2.0.0 --force",
    "scripts.release check",
    "scripts.release rollback",
    "scripts.release check",
    "scripts.monitor",
]


def main() -> None:
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "deploy" / "current.json").write_text(json.dumps({"current": "1.0.0", "history": []}))
    output = []
    for step in STEPS:
        args = step.split()
        done = subprocess.run([sys.executable, "-m", *args], cwd=ROOT,
                              capture_output=True, text=True)
        output.append(f"$ python -m {step}\n{done.stdout}[exit code {done.returncode}]\n")
        print(output[-1])
    (ROOT / "reports" / "demo_output.txt").write_text("\n".join(output), encoding="utf-8")


if __name__ == "__main__":
    main()
