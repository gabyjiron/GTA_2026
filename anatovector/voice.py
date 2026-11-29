"""Read the patient (lay) summary aloud with Gradium text-to-speech.

    uv run python -m anatovector.voice                     # newest output/compare-* folder
    uv run python -m anatovector.voice output/compare-XYZ
    uv run python -m anatovector.voice --language de       # German voice
    uv run python -m anatovector.voice --file some.md --voice <voice_id>

In:  summary_lay.md (written by anatovector.summarize). Markdown and the
     generator comment are stripped, so only the readable sentences are sent.
Out: summary_lay.wav next to it (48 kHz, 16-bit, mono) and voice_log.json
     (voice, characters sent, timing; never the API key).

What is sent to Gradium: only that summary text. No image, no numbers table,
no file names.

Needs GRADIUM_API_KEY in .env (repo root). Long text is split at sentence
boundaries (free plan: 1,500 characters per request) and the audio is joined.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ENDPOINT = "https://api.gradium.ai/api/speech/tts"
VOICES = {"en": "Bla6SbVMczYnOhfK",  # Marlowe, en-us
          "de": "MxhgvuHuUER7qjmL"}  # Jule, de-de
SAMPLE_RATE = 48_000  # output_format "pcm": 48 kHz, 16-bit signed, mono
MAX_CHARS = 1400


class VoiceError(RuntimeError):
    pass


def markdown_to_speech(md: str) -> str:
    """Keep the sentences, drop the markup. Headings become short spoken lines."""
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    lines = []
    for line in md.splitlines():
        line = line.strip()
        if not line or line.startswith("|") or set(line) <= set("-=*_ "):
            continue
        heading = line.startswith("#")
        line = re.sub(r"^#+\s*|^[-*+]\s+|^\d+\.\s+", "", line)
        line = re.sub(r"[*_`>]", "", line).strip()
        if line:
            lines.append(line + ("." if heading and not line.endswith((".", ":", "?", "!")) else ""))
    return "\n".join(lines)


def chunks(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Split at sentence ends so each request stays under the plan's length limit."""
    out, cur = [], ""
    for sent in re.split(r"(?<=[.!?:])\s+", text):
        if cur and len(cur) + len(sent) + 1 > limit:
            out.append(cur)
            cur = ""
        cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def tts_pcm(text: str, voice_id: str, key: str, timeout: float = 120) -> bytes:
    resp = requests.post(
        ENDPOINT,
        json={"text": text, "voice_id": voice_id, "output_format": "pcm", "only_audio": True},
        headers={"x-api-key": key},
        timeout=timeout,
    )
    if not resp.ok:
        raise VoiceError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.content


def speak(text: str, out_wav: Path, voice_id: str) -> dict:
    """Text -> WAV file. Returns a small log dict."""
    load_dotenv(ROOT / ".env")
    key = os.environ.get("GRADIUM_API_KEY", "").strip()
    if not key:
        raise VoiceError("GRADIUM_API_KEY is not set in .env")
    parts, t0 = chunks(text), time.time()
    pcm = b"".join(tts_pcm(p, voice_id, key) for p in parts)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "endpoint": ENDPOINT, "voice_id": voice_id, "requests": len(parts),
            "chars_sent": sum(map(len, parts)), "text_sent": text,
            "audio_seconds": round(len(pcm) / 2 / SAMPLE_RATE, 1),
            "seconds": round(time.time() - t0, 2), "output": out_wav.name}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anatovector.voice", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", help="a compare-* output folder (default: newest)")
    ap.add_argument("--file", type=Path, help="read this markdown/text file instead of <folder>/summary_lay.md")
    ap.add_argument("--language", default="en", choices=sorted(VOICES), help="picks the default voice")
    ap.add_argument("--voice", help="Gradium voice_id (overrides --language)")
    args = ap.parse_args(argv)

    src = args.file
    if src is None:
        folder = args.folder
        if folder is None:
            found = sorted((ROOT / "output").glob("compare-*/summary_lay.md"), key=lambda p: p.stat().st_mtime)
            if not found:
                ap.error("no output/compare-*/summary_lay.md found; run a comparison with summaries first")
            folder = found[-1].parent
        src = folder / "summary_lay.md"
    if not src.exists():
        ap.error(f"{src} not found")

    text = markdown_to_speech(src.read_text())
    out = src.with_suffix(".wav")
    print(f"Speaking {src} ({len(text)} chars) with Gradium ...")
    try:
        log = speak(text, out, args.voice or VOICES[args.language])
    except (VoiceError, requests.RequestException) as e:
        print(f"Gradium failed: {e}", file=sys.stderr)
        return 1
    (src.parent / "voice_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(f"  {out}  ({log['audio_seconds']} s audio, {log['requests']} request(s), {log['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
