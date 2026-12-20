"""Multilingual OCR for English, Urdu (Nastaliq), Pashto, and Roman script screenshots."""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image
from gemini_client import generate


@dataclass
class ImageOCRResult:
    """Text and visual branding extracted from a news image or video keyframe."""

    extracted_text: str
    detected_language: str
    channel_branding: str | None
    ocr_engine: str
    notes: str


def _guess_mime_and_b64(image_bytes: bytes) -> tuple[str, str]:
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((1600, 1600))
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")


def _detect_script_language(text: str, hint: str = "en") -> str:
    if re.search(r"[ټډړږښګڼۍې]", text):
        return "ps"
    if re.search(r"[\u0600-\u06FF]", text):
        return "ur"
    roman_markers = (
        "khabar", "yeh", "hai", "hain", "nahi", "kya", "sazish", "haqeeqat",
        "laazmi", "share", "awam", "hukumat", "wazir", "fauj", "da", "che",
    )
    lower = text.casefold()
    if sum(1 for word in roman_markers if re.search(rf"\b{word}\b", lower)) >= 2:
        return "roman"
    return hint if hint in {"en", "ur", "ps", "roman"} else "en"




def _ocr_with_gemini_vision(image_bytes: bytes, language_hint: str) -> ImageOCRResult | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    mime_type, b64_image = _guess_mime_and_b64(image_bytes)
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    prompt = (
        "Extract ALL visible text in its original script (English, Urdu, Pashto, or Roman script) from this "
        "news screenshot or TV ticker. Return JSON with keys: extracted_text, detected_language (en/ur/ps/roman), "
        "channel_branding (or null), notes."
    )
    try:
        text_out = generate([{"text": prompt}, {"inline_data": {"mime_type": mime_type, "data": b64_image}}], json_output=True)
        parsed = json.loads(text_out)
    except (HTTPError, URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError):
        return None

    extracted_text = str(parsed.get("extracted_text") or "").strip()
    if not extracted_text:
        return None
    detected_lang = str(parsed.get("detected_language") or "").strip().lower()
    if detected_lang not in {"en", "ur", "ps", "roman"}:
        detected_lang = _detect_script_language(extracted_text, language_hint)
    branding = parsed.get("channel_branding")
    return ImageOCRResult(
        extracted_text=extracted_text,
        detected_language=detected_lang,
        channel_branding=str(branding).strip() if branding else None,
        ocr_engine=f"gemini-vision ({model})",
        notes=str(parsed.get("notes") or "Gemini Vision OCR completed.").strip(),
    )


def _ocr_with_local_engines(image_bytes: bytes, language_hint: str) -> ImageOCRResult | None:
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")

    # 1. Try PaddleOCR if installed
    try:
        from paddleocr import PaddleOCR  # type: ignore
        import numpy as np

        lang_map = {"en": "en", "ur": "ur", "ps": "ar", "roman": "en"}
        ocr = PaddleOCR(use_angle_cls=True, lang=lang_map.get(language_hint, "en"), show_log=False)
        res = ocr.ocr(np.asarray(rgb), cls=True)
        lines = [line[1][0] for block in (res or []) for line in (block or []) if line and len(line) > 1]
        text = "\n".join(lines).strip()
        if text:
            return ImageOCRResult(
                extracted_text=text,
                detected_language=_detect_script_language(text, language_hint),
                channel_branding=None,
                ocr_engine="paddleocr",
                notes="Local PaddleOCR extraction completed.",
            )
    except Exception:
        pass

    # 2. Try Tesseract (pytesseract) if binary + package available
    try:
        import pytesseract  # type: ignore

        text = pytesseract.image_to_string(rgb, lang="eng+urd+pus").strip()
        if not text:
            text = pytesseract.image_to_string(rgb, lang="eng").strip()
        if text:
            return ImageOCRResult(
                extracted_text=text,
                detected_language=_detect_script_language(text, language_hint),
                channel_branding=None,
                ocr_engine="tesseract",
                notes="Local Tesseract OCR extraction completed.",
            )
    except Exception:
        pass

    # 3. Try EasyOCR if installed
    try:
        import easyocr  # type: ignore
        import numpy as np

        langs = ["en", "ur"] if language_hint in {"ur", "ps"} else ["en"]
        reader = easyocr.Reader(langs, gpu=False, verbose=False)
        lines = reader.readtext(np.asarray(rgb), detail=0)
        text = "\n".join(str(line) for line in lines).strip()
        if text:
            return ImageOCRResult(
                extracted_text=text,
                detected_language=_detect_script_language(text, language_hint),
                channel_branding=None,
                ocr_engine="easyocr",
                notes="Local EasyOCR extraction completed.",
            )
    except Exception:
        pass

    return None


def extract_text_from_image(image_bytes: bytes, *, language_hint: str = "en") -> ImageOCRResult:
    """Extract text from an image using local OCR or configured Vision LLM engines."""
    for provider in (_ocr_with_gemini_vision, _ocr_with_local_engines):
        result = provider(image_bytes, language_hint)
        if result is not None and result.extracted_text:
            return result

    raise RuntimeError(
        "No OCR engine could extract text from this image. Configure GEMINI_API_KEY "
        "or install Tesseract/PaddleOCR locally."
    )
