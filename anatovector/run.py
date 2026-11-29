"""Run the pipeline on every image you put in input/.

    uv run python -m anatovector.run             # everything in input/
    uv run python -m anatovector.run --no-f13    # offline, no F13 illustrations
    uv run python -m anatovector.run --no-voice  # no Gradium audio of the lay summary

Folder convention:

    input/single/<any name>.png|jpg|jpeg|tif|tiff|dcm
        Each image -> one single-image run (trace + F13 illustration).
        Output: output/<name>-<time>/

    input/pairs/<pair name>/baseline.<ext>
    input/pairs/<pair name>/followup.<ext>
        Each folder -> one before/after comparison.
        Output: output/compare-<pair name>-<time>/

Images in input/ are gitignored. Use de-identified images only.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from . import __main__ as single
from . import compare

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".dcm"}


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)


def _find(folder: Path, stem: str) -> Path | None:
    hits = [p for p in _images(folder) if p.stem.lower() == stem]
    return hits[0] if hits else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anatovector.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=ROOT / "input", help="input folder (default: input/)")
    ap.add_argument("-o", "--out", type=Path, default=ROOT / "output", help="output folder (default: output/)")
    ap.add_argument("--no-f13", action="store_true", help="skip all F13 calls (offline)")
    ap.add_argument("--language", default="en", help="label language for F13 drawings and summaries, e.g. de")
    ap.add_argument("--no-summary", action="store_true", help="skip the Gemini text summaries for pairs")
    ap.add_argument("--no-voice", action="store_true", help="skip the Gradium audio of the lay summary for pairs")
    args = ap.parse_args(argv)

    common = ["-o", str(args.out), "--language", args.language] + (["--no-f13"] if args.no_f13 else [])
    failures = 0

    singles = _images(args.input / "single")
    pairs = sorted(p for p in (args.input / "pairs").glob("*") if p.is_dir())
    if not singles and not pairs:
        print(f"Nothing to do: put images in {args.input}/single/ or {args.input}/pairs/<name>/ (see input/README.md).")
        return 1

    for img in singles:
        print(f"\n=== single: {img.name} ===")
        try:
            single.main([str(img), *common])
        except Exception as e:  # keep going with the other images
            failures += 1
            print(f"FAILED {img.name}: {e}", file=sys.stderr)

    for pair in pairs:
        base, fol = _find(pair, "baseline"), _find(pair, "followup")
        if not (base and fol):
            if _images(pair):
                print(f"\n=== pair: {pair.name} skipped: needs baseline.<ext> and followup.<ext> ===")
            continue
        print(f"\n=== pair: {pair.name} ===")
        # compare names its output after the file stems; copy to <pair>-baseline / <pair>-followup
        # so each pair gets a recognisable output folder.
        with tempfile.TemporaryDirectory() as tmp:
            b = Path(tmp) / f"{pair.name}-baseline{base.suffix}"
            f = Path(tmp) / f"{pair.name}-followup{fol.suffix}"
            shutil.copy(base, b)
            shutil.copy(fol, f)
            # Optional synthetic sidecar (followup.json) + the ground-truth mask it names,
            # so the Dice validation still runs for synthetic pairs.
            for extra in pair.iterdir():
                if extra.is_file() and extra not in (base, fol):
                    name = f"{pair.name}-{extra.name}" if extra.stem.lower() in ("baseline", "followup") else extra.name
                    shutil.copy(extra, Path(tmp) / name)
            try:
                compare.main([str(b), str(f), *common] + (["--no-summary"] if args.no_summary else [])
                             + (["--no-voice"] if args.no_voice else []))
            except Exception as e:
                failures += 1
                print(f"FAILED pair {pair.name}: {e}", file=sys.stderr)

    print(f"\nAll done. Results in {args.out}/" + (f" ({failures} failed)" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
