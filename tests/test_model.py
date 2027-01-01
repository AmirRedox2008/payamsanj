import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.predict import get_model, score_text, verdict_for

SCAM_SAMPLE = "تبریک شما برنده ۵۰ میلیون تومان جایزه شده اید برای دریافت اطلاعات کارت خود را در سایت mellat-verify.top وارد کنید"
SAFE_SAMPLE = "سلام مریم فردا ساعت ۵ دم در خانه‌تون هستم بچه‌ها هم میان خبر کن که پیتزا سفارش بدم"


@pytest.fixture(scope="module")
def model():
    return get_model()


def test_model_loads(model):
    assert model is not None


def test_scam_scores_high():
    score = score_text(SCAM_SAMPLE)
    assert score >= 0.5, f"امتیاز پیامک کلاهبرداری باید بالا باشد، گرفتم {score:.2f}"


def test_safe_scores_low():
    score = score_text(SAFE_SAMPLE)
    assert score < 0.5, f"امتیاز پیام سالم باید پایین باشد، گرفتم {score:.2f}"


def test_verdict_mapping():
    assert verdict_for(0.95) == "scam"
    assert verdict_for(0.6) == "suspicious"
    assert verdict_for(0.1) == "safe"
