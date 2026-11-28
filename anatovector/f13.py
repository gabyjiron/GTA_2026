"""Minimal client for the F13 Espresso API (text in, SVG out).

See the F13 Espresso API documentation. Key facts:
- POST {base}/chat/completions, model "espresso", Bearer auth.
- No image input: image parts in a message are rejected with a 400.
- Max 2 requests/second per email; allow up to 300 s per request.
- 429 / 502 / 504 are worth retrying.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv

DEFAULT_BASE_URL = "https://ls-espresso-openai-yezmxbhcwq-ew.a.run.app/v1"
RETRYABLE = {429, 502, 504}


class F13Error(RuntimeError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"F13 {status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


@dataclass
class F13Result:
    svg: str
    prompt: str
    photo_png_b64: str | None = None


def _load_env() -> None:
    # .env in the repo root (see .env.example).
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def get_api_key() -> str:
    _load_env()
    key = os.environ.get("ESPRESSO_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "ESPRESSO_API_KEY is not set. Put it in .env in the repo root "
            "(see .env.example). Keys expire after 48 hours."
        )
    return key


def generate_svg(
    prompt: str,
    *,
    labels: bool = False,
    language: str = "en",
    photo: bool = False,
    max_attempts: int = 4,
    timeout: float = 300,
) -> F13Result:
    """Send one text prompt to F13 and return the SVG it draws."""
    key = get_api_key()
    base = os.environ.get("ESPRESSO_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    body = {
        "model": "espresso",
        "messages": [{"role": "user", "content": prompt}],
        "labels": labels,
        "language": language,
        "photo": photo,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    for attempt in range(1, max_attempts + 1):
        resp = requests.post(f"{base}/chat/completions", json=body, headers=headers, timeout=timeout)
        if resp.ok:
            data = resp.json()
            svg = data["choices"][0]["message"]["content"] or ""
            photo_b64 = (data.get("generated_image") or {}).get("image", {}).get("b64_json")
            return F13Result(svg=svg, prompt=prompt, photo_png_b64=photo_b64)

        try:
            err = resp.json().get("error", {})
        except ValueError:
            err = {}
        code, message = err.get("code", "unknown"), err.get("message", resp.text[:300])
        if resp.status_code in RETRYABLE and attempt < max_attempts:
            wait = float(resp.headers.get("Retry-After", 2 ** attempt))
            print(f"  F13 {resp.status_code} {code}; retrying in {wait:.0f}s ({attempt}/{max_attempts})")
            time.sleep(wait)
            continue
        raise F13Error(resp.status_code, code, message)

    raise AssertionError("unreachable")
