import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, field_validator

from app.models import MODELS

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "deploy" / "current.json"
app = FastAPI(title="Support Ticket Classifier")


def active_version() -> str:
    """MODEL_VERSION env var overrides the deployed version."""
    if os.getenv("MODEL_VERSION"):
        return os.environ["MODEL_VERSION"]
    return json.loads(STATE_FILE.read_text())["current"]


class Ticket(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def check_text(cls, value: str) -> str:
        value = value.strip()
        if not 3 <= len(value) <= 1000:
            raise ValueError("text must contain 3 to 1000 characters")
        return value


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "path": request.url.path,
            "version": active_version(),
            "status": status,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3),
        }
        log_path = Path(os.getenv("LOG_PATH", ROOT / "logs" / "requests.jsonl"))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    version = active_version()
    if version not in MODELS:
        raise HTTPException(503, "unknown model version")
    return {"status": "ok", "version": version}


@app.post("/predict")
def predict(ticket: Ticket, request: Request):
    version = active_version()
    if version not in MODELS:
        raise HTTPException(503, "unknown model version")
    return {
        "label": MODELS[version](ticket.text),
        "version": version,
        "request_id": request.state.request_id,
    }
