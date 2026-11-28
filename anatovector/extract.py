"""Extract values from an AnatoVector SVG's attributes, and re-measure its shapes.

An AnatoVector SVG carries its numbers in three places:

  1. data-* attributes on each shape  (e.g. data-area-px, data-zone)
  2. the path geometry itself         (the `d` attribute -> area, centroid, ...)
  3. a <metadata> JSON block          (the full metrics.json)

This tool reads 1 and 2 for every measured shape, prints a table, and checks
that the stored area matches the area recomputed from the path. That check is
the point: the vector file is self-describing, so anyone (a frontend, a
records system, a later comparison) can get the values back without our
Python pipeline or the original pixels.

    uv run python -m anatovector.extract output/compare-*/compare.svg
    uv run python -m anatovector.extract compare.svg --csv values.csv
    uv run python -m anatovector.extract compare.svg --metadata   # dump embedded JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .measure import stats_from_d

NS = "{http://www.w3.org/2000/svg}"


def extract(svg_path: Path) -> list[dict]:
    root = ET.parse(svg_path).getroot()
    rows = []
    for el in root.iter(f"{NS}path"):
        d = el.get("d", "")
        data = {k[5:]: v for k, v in el.attrib.items() if k.startswith("data-")}
        el_id = el.get("id")
        if not el_id or not d:
            continue  # only named shapes (lungs, opacity regions) are measurements
        st = stats_from_d(d)
        row = {"id": el_id, **data,
               "geom_area_px": round(st.area_px, 1),
               "geom_centroid": f"{st.centroid_x:.1f},{st.centroid_y:.1f}",
               "geom_bbox": f"{st.bbox_x:.0f},{st.bbox_y:.0f},{st.bbox_w:.0f},{st.bbox_h:.0f}",
               "geom_perimeter_px": round(st.perimeter_px, 1),
               "geom_points": st.n_points}
        if "area-px" in data:
            stored = float(data["area-px"])
            row["area_check"] = "ok" if abs(stored - st.area_px) <= max(1.0, 0.001 * stored) else "MISMATCH"
        rows.append(row)
    return rows


def metadata(svg_path: Path) -> dict | None:
    root = ET.parse(svg_path).getroot()
    for el in root.iter(f"{NS}metadata"):
        if el.text and el.text.strip().startswith("{"):
            return json.loads(el.text)
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anatovector.extract", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("svg", type=Path)
    ap.add_argument("--csv", type=Path, help="also write the table as CSV")
    ap.add_argument("--metadata", action="store_true", help="print the embedded metrics JSON instead")
    args = ap.parse_args(argv)

    if args.metadata:
        m = metadata(args.svg)
        print(json.dumps(m, indent=2) if m else "No metadata block found.")
        return 0

    rows = extract(args.svg)
    if not rows:
        print("No named shapes found.")
        return 1
    keys = list(dict.fromkeys(k for r in rows for k in r))
    show = [k for k in ("id", "phase", "patient-side", "zone", "aerated-pct", "area-px", "geom_area_px", "area_check",
                        "pct-of-lung", "grey-before", "grey-after", "grey-delta", "geom_centroid") if k in keys]
    widths = {k: max(len(k), *(len(str(r.get(k, ""))) for r in rows)) for k in show}
    print("  ".join(k.ljust(widths[k]) for k in show))
    for r in rows:
        print("  ".join(str(r.get(k, "")).ljust(widths[k]) for k in show))

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {args.csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
