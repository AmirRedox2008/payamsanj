import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.predict import (
    SCAM_THRESHOLD,
    SUSPICIOUS_THRESHOLD,
    explain_text,
    get_meta,
    score_text,
    verdict_for,
)

app = FastAPI(
    title="PayamSanj API",
    description="سامانه تشخیص پیامک کلاهبرداری فارسی",
    version="0.2.1",
)


class CheckIn(BaseModel):
    text: str


@app.post("/check")
def check(payload: CheckIn):
    text = payload.text.strip()
    if not text:
        return {"error": "متن خالی است"}
    score = score_text(text)
    return {
        "score": round(score, 4),
        "verdict": verdict_for(score),
        "thresholds": {"scam": SCAM_THRESHOLD, "suspicious": SUSPICIOUS_THRESHOLD},
        "signals": explain_text(text),
        "model_version": get_meta().get("version"),
    }


@app.get("/health")
def health():
    meta = get_meta()
    return {
        "status": "ok",
        "model_version": meta.get("version"),
        "trained_at": meta.get("trained_at"),
    }


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
