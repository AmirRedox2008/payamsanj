import re

CHAR_MAP = {
    "ي": "ی", "ك": "ک", "ة": "ه", "ؤ": "و", "إ": "ا", "أ": "ا", "ٱ": "ا",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5",
    "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4", "۵": "5",
    "۶": "6", "۷": "7", "۸": "8", "۹": "9",
}

STRIP_RE = re.compile(r"[\u064B-\u065F\u0670\u200c\u200f\u200e]")

_WS = re.compile(r"\s+")


def normalize_text(text) -> str:
    text = str(text)
    if not text or text in ("nan", "none", "None"):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans(CHAR_MAP))
    text = STRIP_RE.sub("", text)
    text = _WS.sub(" ", text).strip()
    return text
