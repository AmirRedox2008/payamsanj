import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "model_version" in data


def test_check_scam():
    r = client.post(
        "/check",
        json={"text": "برنده شدید در قرعه کشی بانک ملی سکه بهار آزادی اطلاعات کارت خود را در سایت melli-prize.top وارد کنید"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["verdict"] in ("scam", "suspicious")
    assert 0 <= data["score"] <= 1


def test_check_safe():
    r = client.post(
        "/check",
        json={"text": "سلام فردا ساعت پنج دم در خانه‌تون هستم خبر کن پیتزا سفارش بدم"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["verdict"] == "safe"


def test_check_empty():
    r = client.post("/check", json={"text": "   "})
    assert r.status_code == 200
    assert "error" in r.json()


def test_web_page_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "پیام‌سنج" in r.text
