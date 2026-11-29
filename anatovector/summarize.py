"""Text summaries of a comparison, written by Gemini from the measured values.

    uv run python -m anatovector.summarize                 # newest output/compare-* folder
    uv run python -m anatovector.summarize output/compare-XYZ
    uv run python -m anatovector.summarize --show-prompts  # print exactly what is sent

Two audiences, two prompts (editable, in anatovector/prompts/):
    lay.md        plain-language summary for a patient or family member
    clinician.md  technical summary for a clinician

What is sent to Gemini: the prompt text + a FACTS JSON built from metrics.json
(numbers, sides, zones, quality, overlay mapping). No image, no pixels, no file
names, no DICOM metadata.

Writes into the comparison folder:
    summary_lay.md        the lay summary
    summary_clinician.md  the clinician summary
    llm_log.json          for each call: model, endpoint, full system prompt, full
                          user message (FACTS), raw response, token usage, timing.
                          The API key is never written anywhere.

Needs GEMINI_API_KEY in .env (repo root). Model: GEMINI_MODEL in .env, or
--model; default gemini-3.5-flash-lite.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = Path(__file__).resolve().parent / "prompts"
AUDIENCES = ("lay", "clinician")
DEFAULT_MODEL = "gemini-3.5-flash-lite"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class SummaryError(RuntimeError):
    pass


# ------------------------------------------------------------------ what Gemini sees


def build_facts(m: dict) -> dict:
    """The only data sent to Gemini: measured values from metrics.json, no file names or pixels."""
    reg, f13 = m.get("registration", {}), m.get("f13") or {}
    return {
        "disclaimer": m.get("disclaimer"),
        "orientation_assumption": m.get("orientation_assumption"),
        "units": m.get("units"),
        "pixel_spacing_mm": m.get("baseline", {}).get("pixel_spacing_mm"),
        "image_size_px": [m.get("baseline", {}).get("width"), m.get("baseline", {}).get("height")],
        "followup_is_synthetic": bool(m.get("followup", {}).get("synthetic")),
        "registration": {k: reg.get(k) for k in ("method", "fit_region", "correlation", "translation_px")},
        "brightness_normalization": m.get("brightness_normalization"),
        "diff_settings": m.get("diff"),
        "segmentation_note": "Lungs outlined by Otsu threshold + largest dark components: captures aerated "
                             "(air-filled) lung only; dense lung falls outside the outline. Heuristic, not a trained model.",
        "lungs": [
            {"patient_side": L["patient_side"], "image_side": L["image_side"],
             "aerated_area_px": {"before": L["baseline"]["vector"]["area_px"], "after": L["followup"]["vector"]["area_px"]},
             "aerated_fraction_pct": {"before": L["baseline"]["aerated_fraction_pct"], "after": L["followup"]["aerated_fraction_pct"]},
             "mean_grey": {"before": L["baseline"]["mean_grey"], "after": L["followup"]["mean_grey"]},
             "change": L["change"]}
            for L in m.get("lungs", [])
        ],
        "regions_whiter_than_before": [
            {k: g.get(k) for k in ("id", "patient_side", "zone", "pct_of_lung_area", "mean_grey_before",
                                   "mean_grey_after", "mean_grey_delta", "max_grey_delta", "area_mm2")}
            | {"area_px": g["vector"]["area_px"], "centroid_px": [g["vector"]["centroid_x"], g["vector"]["centroid_y"]]}
            for g in m.get("opacity_regions", [])
        ],
        "validation_against_synthetic_ground_truth": {  # file name dropped on purpose
            k: v for k, v in (m.get("validation_against_ground_truth") or {}).items() if k != "ground_truth"} or None,
        "illustration_overlay": {
            "present": bool(f13.get("ok") and f13.get("delta_overlay")),
            "what": "Generic textbook thorax drawn by the F13 API from a text prompt (never sees the X-ray). "
                    "The measured change is drawn on its lungs in red, numbered like the regions.",
            "method": (f13.get("delta_overlay") or {}).get("method"),
            "note": f13.get("note"),
        },
    }


def load_prompt(audience: str) -> str:
    return (PROMPTS / f"{audience}.md").read_text()


def user_message(facts: dict, language: str) -> str:
    lang = "" if language == "en" else f"\nWrite the summary in this language: {language}.\n"
    return f"FACTS:\n```json\n{json.dumps(facts, indent=2)}\n```\n{lang}"


# ------------------------------------------------------------------ Gemini call


def call_gemini(system: str, user: str, model: str, timeout: float = 60, attempts: int = 3) -> dict:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SummaryError("GEMINI_API_KEY is not set. Put it in .env in the repo root (see .env.example).")
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
    }
    url = ENDPOINT.format(model=model)
    for i in range(attempts):
        t0 = time.time()
        try:
            resp = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=timeout)
        except requests.RequestException as e:
            err = f"network error: {e}"
        else:
            if resp.ok:
                data = resp.json()
                try:
                    text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
                except (KeyError, IndexError) as e:
                    raise SummaryError(f"unexpected response shape: {json.dumps(data)[:400]}") from e
                return {"text": text, "raw": data, "seconds": round(time.time() - t0, 2), "request": body, "url": url}
            err = f"HTTP {resp.status_code}: {resp.text[:400]}"
            if resp.status_code not in (429, 500, 502, 503, 504):
                raise SummaryError(err)
        if i < attempts - 1:
            time.sleep(2 ** (i + 1))
    raise SummaryError(err)


# ------------------------------------------------------------------ run on a folder


def summarize_dir(folder: Path, model: str | None = None, language: str = "en", show_prompts: bool = False) -> dict:
    load_dotenv(ROOT / ".env")
    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    m = json.loads((folder / "metrics.json").read_text())
    facts = build_facts(m)
    user = user_message(facts, language)
    log = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model,
           "sent_to_gemini": "prompt text + FACTS JSON only (no image, pixels or file names)", "calls": {}}
    for aud in AUDIENCES:
        system = load_prompt(aud)
        print(f"      [{aud}] prompt: anatovector/prompts/{aud}.md ({len(system)} chars) + FACTS ({len(user)} chars) -> {model}")
        if show_prompts:
            print(f"\n----- SYSTEM ({aud}) -----\n{system}\n----- USER -----\n{user}\n-----")
        res = call_gemini(system, user, model)
        usage = res["raw"].get("usageMetadata", {})
        print(f"      [{aud}] {res['seconds']}s, tokens in/out: {usage.get('promptTokenCount')}/{usage.get('candidatesTokenCount')}")
        (folder / f"summary_{aud}.md").write_text(
            f"<!-- Generated by {model} from metrics.json via anatovector/prompts/{aud}.md. "
            f"Not a diagnosis. Full request/response in llm_log.json. -->\n\n{res['text']}\n")
        log["calls"][aud] = {"prompt_file": f"anatovector/prompts/{aud}.md", "endpoint": res["url"],
                             "request": res["request"], "response": res["raw"], "seconds": res["seconds"]}
    (folder / "llm_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    return log


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anatovector.summarize", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", help="a compare-* output folder (default: newest)")
    ap.add_argument("--model", help=f"Gemini model (default: GEMINI_MODEL or {DEFAULT_MODEL})")
    ap.add_argument("--language", default="en")
    ap.add_argument("--show-prompts", action="store_true", help="print the full prompts and FACTS before sending")
    args = ap.parse_args(argv)
    folder = args.folder
    if folder is None:
        found = sorted((ROOT / "output").glob("compare-*/metrics.json"), key=lambda p: p.stat().st_mtime)
        if not found:
            ap.error("no output/compare-*/metrics.json found; run a comparison first")
        folder = found[-1].parent
    if not (folder / "metrics.json").exists():
        ap.error(f"no metrics.json in {folder}")
    print(f"Summarizing {folder}")
    try:
        summarize_dir(folder, args.model, args.language, args.show_prompts)
    except SummaryError as e:
        print(f"Gemini failed: {e}", file=sys.stderr)
        return 1
    for f in ("summary_lay.md", "summary_clinician.md", "llm_log.json"):
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
