"""CLI: chest X-ray image in -> layered SVG out.

    uv run python -m anatovector samples/chest_xray_pa.png
    uv run python -m anatovector scan.dcm --no-f13
    uv run python -m anatovector xray.jpg --prompt "the human lungs, labelled" --levels 8

Writes into output/<stem>-<timestamp>/:
    anatovector.svg   combined: source trace panel + F13 illustration panel
    trace.svg         source-derived layers only, original pixel coordinates
    f13.svg           raw F13 response (if F13 was called)
    provenance.json   what was traced / generated, how, and from what
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .compose import compose, source_svg
from .f13 import F13Error, generate_svg
from .xray import body_outline, load_xray, segment_lungs, trace_edges, trace_tones

DEFAULT_PROMPT = (
    "labelled textbook diagram of the human thorax, anterior view, "
    "showing the rib cage, clavicles, both lungs, the heart and the diaphragm"
)
ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anatovector", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path, help="X-ray image: PNG, JPEG, TIFF or DICOM (.dcm)")
    ap.add_argument("-o", "--out", type=Path, default=ROOT / "output", help="output directory (default: output/)")
    ap.add_argument("--levels", type=int, default=6, help="tone bands in the vector trace (default 6)")
    ap.add_argument("--no-f13", action="store_true", help="skip the F13 call (offline, trace only)")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="text prompt sent to F13")
    ap.add_argument("--language", default="en", help="label language for F13 drawings, e.g. de")
    ap.add_argument("--embed-original", action="store_true", help="embed the original pixels under the trace (makes the SVG raster+vector)")
    args = ap.parse_args(argv)

    if not args.image.exists():
        ap.error(f"image not found: {args.image}")

    t0 = time.time()
    print(f"[1/3] Vectorizing {args.image.name} locally ...")
    x = load_xray(args.image)
    tones = trace_tones(x, levels=args.levels)
    edges = trace_edges(x)
    body = body_outline(x)
    lungs, _ = segment_lungs(x)
    layers = [tones, edges, body, lungs]
    print(f"      {x.width}x{x.height}px; lungs found: {len(lungs.paths)}; tone bands: {len(tones.paths)}")

    f13_svg = None
    f13_png = None
    f13_error = None
    if not args.no_f13:
        print("[2/3] Asking F13 for the illustration (can take up to a few minutes) ...")
        try:
            res = generate_svg(args.prompt, language=args.language, photo=True)
            f13_svg = res.svg
            f13_png = base64.b64decode(res.photo_png_b64) if res.photo_png_b64 else None
            print(f"      got {len(f13_svg) // 1024} KB SVG")
        except F13Error as e:
            f13_error = str(e)
            print(f"      F13 failed, continuing with the trace only: {e}", file=sys.stderr)
    else:
        print("[2/3] F13 skipped (--no-f13)")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out / f"{args.image.stem}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)

    provenance = {
        "schema_version": "0.1.0",
        "tool": f"anatovector {__version__}",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "region": "thorax",
        "disclaimer": "Educational visualization. Not a diagnostic device. Generated anatomy is illustrative.",
        "source": x.meta,
        "coordinate_frame": "source layers use original image pixel coordinates (origin top-left)",
        "layers": [
            {"id": l.id, "title": l.title, "provenance": l.provenance, "method": l.method, "review_status": l.review_status}
            for l in layers
        ],
        "f13": {"prompt": None if args.no_f13 else args.prompt, "ok": f13_svg is not None, "error": f13_error,
                "note": "F13 accepts text only; the illustration is not conditioned on the input image."},
    }

    print("[3/3] Composing SVG ...")
    hidden = {"xray-edges", "body-outline"}  # present in the file, toggled off by default
    (out / "trace.svg").write_text(source_svg(x, layers, embed_original=args.embed_original, hidden=hidden))
    (out / "anatovector.svg").write_text(
        compose(x, layers, f13_svg=f13_svg, f13_prompt=args.prompt, embed_original=args.embed_original,
                hidden=hidden, provenance=provenance)
    )
    if f13_svg:
        (out / "f13.svg").write_text(f13_svg)
    if f13_png:
        (out / "f13.png").write_bytes(f13_png)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))

    print(f"Done in {time.time() - t0:.0f}s -> {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name:18} {f.stat().st_size / 1024:8.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
