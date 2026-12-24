"""Gated deploy, recovery check and rollback.

  python -m scripts.release deploy 1.1.0
  python -m scripts.release check
  python -m scripts.release rollback
"""
import argparse
import json
import sys

from fastapi.testclient import TestClient

from app.main import STATE_FILE, app
from app.models import MODELS
from scripts.evaluate import evaluate


def deploy(version: str, force: bool = False) -> bool:
    if not force and not evaluate(version)["passed"]:
        print(f"DEPLOY BLOCKED: {version} failed the release gate")
        return False
    state = json.loads(STATE_FILE.read_text())
    state["history"].append(state["current"])
    state["current"] = version
    STATE_FILE.write_text(json.dumps(state))
    print(f"DEPLOYED {version}" + (" (gate bypassed: rollback drill)" if force else ""))
    return True


def rollback() -> bool:
    state = json.loads(STATE_FILE.read_text())
    if not state["history"]:
        print("Nothing to roll back to")
        return False
    bad, state["current"] = state["current"], state["history"].pop()
    STATE_FILE.write_text(json.dumps(state))
    print(f"ROLLED BACK {bad} -> {state['current']}")
    return True


def check() -> bool:
    """Health check plus one known case per class."""
    client = TestClient(app)
    ok = client.get("/health").status_code == 200
    cases = {
        "Please refund my payment": "billing",
        "The app crashes with an error": "technical",
        "I forgot my account password": "account",
        "What are your office hours": "general",
    }
    for text, expected in cases.items():
        got = client.post("/predict", json={"text": text}).json().get("label")
        print(f"  {text!r}: expected={expected} got={got}")
        ok = ok and got == expected
    print("RECOVERY CHECK:", "PASS" if ok else "FAIL")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["deploy", "rollback", "check"])
    parser.add_argument("version", nargs="?", choices=MODELS)
    parser.add_argument("--force", action="store_true", help="only for the rollback drill")
    args = parser.parse_args()
    if args.action == "deploy":
        if not args.version:
            parser.error("deploy needs a version")
        ok = deploy(args.version, args.force)
    else:
        ok = rollback() if args.action == "rollback" else check()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
