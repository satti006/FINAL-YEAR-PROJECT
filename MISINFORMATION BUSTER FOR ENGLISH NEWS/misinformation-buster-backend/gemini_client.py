"""Shared Gemini API client for text, JSON, image and audio requests."""

import json
import os
from urllib.request import Request, urlopen


def generate(parts, *, system=None, json_output=False, timeout=30):
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the backend .env file.")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    body = {"contents": [{"role": "user", "parts": parts}]}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_output:
        body["generationConfig"] = {"responseMimeType": "application/json"}
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return "".join(part.get("text", "") for part in payload["candidates"][0]["content"]["parts"])
