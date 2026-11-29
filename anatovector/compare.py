"""Compare two chest X-rays of the same person as VECTORS.

    uv run python -m anatovector.compare BASELINE FOLLOWUP [--no-f13] [--threshold 15]

Pipeline (each step is explained in docs/PIPELINE.md):

  1. load      both images (PNG/JPEG/TIFF/DICOM) -> grayscale
  2. register  follow-up onto baseline (affine ECC), so the same anatomy has
               the same coordinates; everything after is in BASELINE pixels
  3. normalize follow-up brightness to baseline using tissue OUTSIDE the lungs
  4. vectorize both: tone trace + lung outlines (same code as the single run)
  5. diff      brightness change inside the baseline lungs -> iso-contours
               ("whiter than before" regions) -> SVG paths
  6. measure   every path with vector geometry (area, centroid, bbox) and
               every lung with before/after attributes
  7. write     compare.svg (visual, all values stored as data-* attributes),
               metrics.json, report.md (plain language), single-panel SVGs

Orientation assumption: standard radiographic display of a frontal film
(patient's right on the image left). Stated in every output.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .compose import SVG_NS, XLINK_NS, _layer_xml
from .f13 import F13Error, generate_svg
from .f13_overlay import THORAX_PROMPT, delta_on_f13, f13_lungs_group
from .summarize import SummaryError, summarize_dir
from .voice import VOICES, VoiceError, markdown_to_speech, speak
from .measure import dice, iou, mean_boundary_distance, rasterize_d, stats_from_d
from .xray import Layer, XrayImage, _contours_to_d, load_xray, prepare, segment_lungs, trace_tones

ROOT = Path(__file__).resolve().parent.parent
PATIENT_SIDE = {"image-left": "right", "image-right": "left"}  # standard PA display


# ------------------------------------------------------------------ 2. registration


def register(base: XrayImage, follow: np.ndarray, exclude: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Warp `follow` (uint8, any size) onto the baseline grid with an affine ECC fit.

    `exclude` (baseline lung mask, any resolution) is left out of the fit, so a
    new opacity inside the lungs cannot pull the alignment: bones, mediastinum
    and soft tissue drive it instead.
    """
    h, w = base.height, base.width
    if follow.shape != (h, w):
        follow = cv2.resize(follow, (w, h), interpolation=cv2.INTER_AREA)

    s = 512 / max(h, w)
    a = cv2.GaussianBlur(cv2.resize(base.original, None, fx=s, fy=s), (5, 5), 0).astype(np.float32) / 255
    b = cv2.GaussianBlur(cv2.resize(follow, None, fx=s, fy=s), (5, 5), 0).astype(np.float32) / 255
    warp = np.eye(2, 3, dtype=np.float32)
    fit_mask = None
    info = {"method": "OpenCV findTransformECC, MOTION_AFFINE, on 512px blurred copies"}
    if exclude is not None:
        ex = cv2.resize(exclude.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
        fit_mask = (1 - cv2.dilate(ex, np.ones((9, 9), np.uint8))).astype(np.uint8)
        info["fit_region"] = "outside the baseline lung fields"
    try:
        cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), fit_mask, 5)
        info["correlation"] = round(float(cc), 4)
    except cv2.error as e:
        info["error"] = f"ECC did not converge, using identity: {e.msg if hasattr(e, 'msg') else e}"
        warp = np.eye(2, 3, dtype=np.float32)

    W = warp.copy()
    W[:, 2] /= s  # translation back to full resolution
    info["affine_follow_to_base"] = [[round(float(v), 5) for v in row] for row in W]
    info["translation_px"] = [round(float(W[0, 2]), 1), round(float(W[1, 2]), 1)]
    reg = cv2.warpAffine(follow, W, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return reg, info


# ------------------------------------------------------------------ 3. normalization


def normalize_to(base: np.ndarray, follow: np.ndarray, ref_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Linear brightness match: map follow's p5/p95 onto base's p5/p95 inside ref_mask."""
    b5, b95 = np.percentile(base[ref_mask > 0], (5, 95))
    f5, f95 = np.percentile(follow[ref_mask > 0], (5, 95))
    gain = (b95 - b5) / max(f95 - f5, 1e-6)
    out = (follow.astype(np.float32) - f5) * gain + b5
    return out, {"gain": round(float(gain), 4), "offset": round(float(b5 - f5 * gain), 2),
                 "reference": "pixels outside the dilated baseline lung fields"}


# ------------------------------------------------------------------ helpers


def _zone(cy: float, y0: float, h: float) -> str:
    r = (cy - y0) / max(h, 1e-6)
    return "upper" if r < 1 / 3 else "middle" if r < 2 / 3 else "lower"


def _lung_paths(layer: Layer) -> dict[str, str]:
    return {p["id"]: p["d"] for p in layer.paths}


def _pct(a: float, b: float) -> float | None:
    return round(100 * (b - a) / a, 1) if a else None


# ------------------------------------------------------------------ main comparison


def compare(base_path: Path, follow_path: Path, threshold: float = 15.0) -> dict:
    """Run steps 1-6. Returns everything needed to write outputs."""
    base = load_xray(base_path)
    follow_raw = load_xray(follow_path)

    _, base_mask_pre = segment_lungs(base)
    reg, reg_info = register(base, follow_raw.original, exclude=base_mask_pre)
    follow = prepare(reg, {**follow_raw.meta, "registered_to": base_path.name}, follow_path)

    # Vectorize both (same code as the single-image pipeline).
    base_tones, fol_tones = trace_tones(base), trace_tones(follow)
    base_lungs, base_mask_w = segment_lungs(base)
    fol_lungs, fol_mask_w = segment_lungs(follow)
    base_lungs.id, fol_lungs.id = "baseline-lungs", "followup-lungs"
    base_lungs.title, fol_lungs.title = "Baseline lung fields", "Follow-up aerated lung fields"
    for p in fol_lungs.paths:
        p.update({"fill": "none", "stroke": "#ea580c", "stroke-width": "6"})
    for p in base_lungs.paths:
        p.update({"fill": "none", "stroke": "#2563eb", "stroke-width": "6", "stroke-dasharray": "24 14"})

    gh, gw = base.work.shape
    sc = base.scale

    # Brightness diff on the plain (non-CLAHE) grayscale at working resolution.
    b_grey = cv2.resize(base.original, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32)
    f_grey = cv2.resize(follow.original, (gw, gh), interpolation=cv2.INTER_AREA)
    lung_union = base_mask_w.astype(np.uint8)
    outside = 1 - cv2.dilate(lung_union, np.ones((31, 31), np.uint8))
    f_norm, norm_info = normalize_to(b_grey, f_grey, outside)
    delta = cv2.GaussianBlur(f_norm - b_grey, (0, 0), 3)

    roi = cv2.dilate(lung_union, np.ones((7, 7), np.uint8))
    whiter = ((delta > threshold) & (roi > 0)).astype(np.uint8)
    whiter = cv2.morphologyEx(whiter, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    min_area = 0.005 * lung_union.sum()

    # Air threshold (Otsu on baseline lungs + surroundings) for the "aerated fraction" attribute.
    t_air, _ = cv2.threshold(b_grey.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ---- per-lung attributes (before vs after)
    base_d, fol_d = _lung_paths(base_lungs), _lung_paths(fol_lungs)
    spacing = base.meta.get("pixel_spacing_mm")
    mm2 = (spacing[0] * spacing[1]) if spacing else None
    lungs = []
    for lid, d in base_d.items():
        side = lid.replace("lung-", "")
        bstats = stats_from_d(d)
        bm = rasterize_d(d, gw, gh, sc)
        # follow-up lung(s) whose centroid falls inside this baseline lung's bbox
        fds = [fd for fd in fol_d.values()
               if bstats.bbox_x <= stats_from_d(fd).centroid_x <= bstats.bbox_x + bstats.bbox_w]
        fd = "".join(fds)
        fstats = stats_from_d(fd) if fd else None
        fm = rasterize_d(fd, gw, gh, sc) if fd else np.zeros_like(bm)
        inside = bm > 0
        lungs.append({
            "id": lid, "image_side": side, "patient_side": PATIENT_SIDE[side],
            "baseline": {"vector": bstats.as_dict(),
                         "mean_grey": round(float(b_grey[inside].mean()), 1),
                         "aerated_fraction_pct": round(100 * float((b_grey[inside] < t_air).mean()), 1)},
            "followup": {"vector": fstats.as_dict() if fstats else None,
                         "mean_grey": round(float(f_norm[inside].mean()), 1),
                         "aerated_fraction_pct": round(100 * float((f_norm[inside] < t_air).mean()), 1)},
            "change": {
                "aerated_area_change_pct": _pct(bstats.area_px, fstats.area_px if fstats else 0),
                "mean_grey_delta": round(float(f_norm[inside].mean() - b_grey[inside].mean()), 1),
                "outline_iou": round(iou(bm, fm), 3),
                "outline_mean_shift_px": round(mean_boundary_distance(bm, fm) * sc, 1),
            },
            "_mask": bm, "_bbox": bstats,
        })

    # ---- opacity regions: contour -> vector path -> geometry + attributes
    contours, _ = cv2.findContours(whiter, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = sorted([c for c in contours if cv2.contourArea(c) >= min_area], key=cv2.contourArea, reverse=True)
    regions = []
    for i, c in enumerate(contours, start=1):
        d = _contours_to_d([c], sc, eps_px=1.5)
        st = stats_from_d(d)
        m = rasterize_d(d, gw, gh, sc) > 0
        owner = max(lungs, key=lambda L: (L["_mask"] & m).sum())
        bb = owner["_bbox"]
        zone = _zone(st.centroid_y, bb.bbox_y, bb.bbox_h)
        regions.append({
            "id": f"opacity-{i}", "d": d,
            "vector": st.as_dict(),
            "lung": owner["id"], "image_side": owner["image_side"], "patient_side": owner["patient_side"],
            "zone": zone,
            "pct_of_lung_area": round(100 * st.area_px / max(bb.area_px, 1e-6), 1),
            "mean_grey_before": round(float(b_grey[m].mean()), 1),
            "mean_grey_after": round(float(f_norm[m].mean()), 1),
            "mean_grey_delta": round(float(delta[m].mean()), 1),
            "max_grey_delta": round(float(delta[m].max()), 1),
            "area_mm2": round(st.area_px * mm2, 1) if mm2 else None,
        })

    # Iso-delta contours (vector heat map of "how much whiter"), 3 levels.
    iso_paths = []
    for k, (lvl, op) in enumerate(((threshold, 0.25), (2 * threshold, 0.4), (3 * threshold, 0.55)), start=1):
        mk = ((delta > lvl) & (roi > 0)).astype(np.uint8)
        cs, _ = cv2.findContours(mk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        dd = _contours_to_d(cs, sc, eps_px=1.5, min_area=min_area / 4)
        if dd:
            iso_paths.append({"d": dd, "fill": "#dc2626", "fill-opacity": str(op), "fill-rule": "evenodd",
                              "data-delta-min": int(lvl)})
    iso_layer = Layer("density-increase", "Brightness increase (iso-contours)", "source_derived",
                      f"Gaussian-smoothed follow-up minus baseline, contours at +{threshold:g}/+{2*threshold:g}/+{3*threshold:g} grey levels",
                      iso_paths)

    # Optional ground-truth check (only exists for synthetic follow-ups).
    validation = None
    sidecar = follow_path.with_suffix(".json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        gt_path = follow_path.parent / str(meta.get("ground_truth_mask", ""))
        if meta.get("synthetic") and gt_path.is_file():
            gt = cv2.imread(str(gt_path), 0)
            gt = cv2.resize(gt, (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
            det = np.zeros((gh, gw), bool)
            for r in regions:
                det |= rasterize_d(r["d"], gw, gh, sc) > 0
            validation = {"ground_truth": gt_path.name, "dice": round(dice(det, gt), 3), "iou": round(iou(det, gt), 3),
                          "note": "Synthetic ground truth: measures whether the pipeline finds the change we inserted."}

    lung_masks = {L["image_side"]: L["_mask"] for L in lungs}  # working grid, for the F13 overlay
    for L in lungs:
        L.pop("_mask"), L.pop("_bbox")

    # Unique, self-describing lung paths: phase prefix + measured values as data-* attributes.
    by_id = {L["id"]: L for L in lungs}
    for phase, layer in (("baseline", base_lungs), ("followup", fol_lungs)):
        for pth in layer.paths:
            L = by_id.get(pth["id"])
            st = stats_from_d(pth["d"])
            pth.update({"data-phase": phase, "data-area-px": round(st.area_px, 1)})
            if L:
                pth.update({"data-patient-side": L["patient_side"],
                            "data-aerated-pct": L[phase]["aerated_fraction_pct"],
                            "data-grey-mean": L[phase]["mean_grey"]})
            pth["id"] = f"{phase}-{pth['id']}"

    return {
        "base": base, "follow": follow, "base_tones": base_tones, "fol_tones": fol_tones,
        "base_lungs": base_lungs, "fol_lungs": fol_lungs, "iso_layer": iso_layer,
        "metrics": {
            "schema_version": "0.1.0",
            "tool": f"anatovector {__version__}",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "disclaimer": "Educational visualization, not a diagnosis. Values are image measurements in pixels, "
                          "not clinical measurements. A clinician interprets the X-rays.",
            "orientation_assumption": "standard frontal display: image-left = patient's right",
            "units": {"length": "px (baseline image)", "area": "px^2", "grey": "0-255 after brightness matching",
                      "calibrated": bool(mm2)},
            "baseline": {"file": base_path.name, **{k: v for k, v in base.meta.items() if k != "source_file"}},
            "followup": {"file": follow_path.name, "synthetic": bool(validation)},
            "registration": reg_info,
            "brightness_normalization": norm_info,
            "diff": {"threshold_grey": threshold, "min_region_area_px": round(min_area * sc * sc),
                     "air_threshold_grey": round(float(t_air), 1)},
            "lungs": lungs,
            "opacity_regions": [{k: v for k, v in r.items() if k != "d"} for r in regions],
            "validation_against_ground_truth": validation,
        },
        "regions": regions,
        "delta": delta, "work_scale": sc, "lung_masks": lung_masks,
    }


# ------------------------------------------------------------------ 7. outputs


def plain_summary(m: dict) -> list[str]:
    """Patient-friendly sentences, generated only from measured values."""
    lines = []
    regs = m["opacity_regions"]
    if not regs:
        lines.append("No area in the lungs looks clearly whiter on the new image than on the earlier one.")
    for r in regs:
        lines.append(
            f"Area {r['id'].split('-')[1]}: the {r['zone']} part of the {r['patient_side']} lung looks whiter (denser) "
            f"than before. It covers about {r['pct_of_lung_area']:.0f}% of that lung on the image.")
    for L in m["lungs"]:
        b, f = L["baseline"]["aerated_fraction_pct"], L["followup"]["aerated_fraction_pct"]
        if abs(f - b) >= 3:
            lines.append(f"The dark, air-filled part of the {L['patient_side']} lung went from about {b:.0f}% to {f:.0f}% of the lung.")
    lines.append("On an X-ray, air looks dark and fluid or tissue looks white. Your doctor explains what this means for you.")
    return lines


def _metrics_table(m: dict) -> list[list[str]]:
    rows = [["Measurement", "Lung", "Before", "After", "Change"]]
    for L in m["lungs"]:
        b, f, c = L["baseline"], L["followup"], L["change"]
        name = f"{L['patient_side']} ({L['image_side']})"
        fa = f["vector"]["area_px"] if f["vector"] else 0
        rows += [
            ["Aerated lung area (px²)", name, f"{b['vector']['area_px']:,.0f}", f"{fa:,.0f}", f"{c['aerated_area_change_pct']:+.1f}%" if c["aerated_area_change_pct"] is not None else "n/a"],
            ["Air-filled (dark) share", name, f"{b['aerated_fraction_pct']:.1f}%", f"{f['aerated_fraction_pct']:.1f}%", f"{f['aerated_fraction_pct'] - b['aerated_fraction_pct']:+.1f} pts"],
            ["Mean brightness (0-255)", name, f"{b['mean_grey']:.1f}", f"{f['mean_grey']:.1f}", f"{c['mean_grey_delta']:+.1f}"],
            ["Outline overlap (IoU)", name, "", "", f"{c['outline_iou']:.3f}"],
        ]
    return rows


def _copy_without_ids(layer: Layer, prefix: str) -> Layer:
    """Same shapes for display in another panel; path ids dropped so every SVG id stays unique."""
    paths = [{k: v for k, v in p.items() if k != "id"} for p in layer.paths]
    return Layer(prefix + layer.id, layer.title, layer.provenance, layer.method, paths, layer.review_status)


def _panel_title(x: float, y: float, size: float, text: str, sub: str = "") -> str:
    s = f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size:.0f}" font-weight="600" fill="#111">{escape(text)}</text>'
    if sub:
        s += f'<text x="{x:.0f}" y="{y + size * 1.25:.0f}" font-size="{size * 0.72:.0f}" fill="#555">{escape(sub)}</text>'
    return s


def build_compare_svg(r: dict, f13_svg: str | None, f13_prompt: str | None) -> str:
    base, m = r["base"], r["metrics"]
    W, H = base.width, base.height
    gap = round(W * 0.04)
    fs = H * 0.022
    head = fs * 3.4
    n_panels = 4 if f13_svg else 3
    table = _metrics_table(m)
    summary = plain_summary(m)
    foot_h = fs * 1.7 * (len(table) + len(summary) + 5)
    total_w = n_panels * W + (n_panels - 1) * gap
    total_h = head + H + foot_h

    def ox(i):
        return i * (W + gap)

    out = [
        f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{total_w:.0f}" height="{total_h:.0f}" '
        f'viewBox="0 0 {total_w:.0f} {total_h:.0f}" font-family="Helvetica, Arial, sans-serif">',
        f'<metadata id="anatovector-metrics">{escape(json.dumps(m))}</metadata>',
        f'<rect width="{total_w:.0f}" height="{total_h:.0f}" fill="#fff"/>',
    ]

    # Panel 1: baseline
    out.append(_panel_title(ox(0), fs * 1.3, fs, "1 · Earlier image (baseline)", m["baseline"]["file"]))
    out.append(f'<g id="panel-baseline" transform="translate({ox(0)},{head:.0f})"><rect width="{W}" height="{H}" fill="#000"/>'
               f'{_layer_xml(r["base_tones"])}{_layer_xml(r["base_lungs"])}</g>')

    # Panel 2: follow-up
    sub = m["followup"]["file"] + ("  ·  SYNTHETIC" if m["followup"]["synthetic"] else "")
    out.append(_panel_title(ox(1), fs * 1.3, fs, "2 · New image (follow-up, aligned)", sub))
    fol_tones = r["fol_tones"]
    fol_tones.id = "followup-tones"
    out.append(f'<g id="panel-followup" transform="translate({ox(1)},{head:.0f})"><rect width="{W}" height="{H}" fill="#000"/>'
               f'{_layer_xml(fol_tones)}{_layer_xml(r["fol_lungs"])}</g>')

    # Panel 3: differences
    out.append(_panel_title(ox(2), fs * 1.3, fs, "3 · What changed", "red = whiter than before · blue dashed = earlier lung outline · orange = new"))
    base_faint = Layer("diff-context", "Baseline tone trace (context)", "source_derived", r["base_tones"].method,
                       r["base_tones"].paths)
    out.append(f'<g id="panel-diff" transform="translate({ox(2)},{head:.0f})"><rect width="{W}" height="{H}" fill="#111"/>'
               f'<g opacity="0.45">{_layer_xml(base_faint)}</g>{_layer_xml(r["iso_layer"])}'
               f'{_layer_xml(_copy_without_ids(r["base_lungs"], "diff-"))}'
               f'{_layer_xml(_copy_without_ids(r["fol_lungs"], "diff-"))}')
    out.append('<g id="opacity-regions" data-provenance="source_derived">')
    for reg in r["regions"]:
        v = reg["vector"]
        attrs = {
            "id": reg["id"], "d": reg["d"], "fill": "none", "stroke": "#fde047", "stroke-width": "5",
            "data-lung": reg["lung"], "data-patient-side": reg["patient_side"], "data-zone": reg["zone"],
            "data-area-px": v["area_px"], "data-pct-of-lung": reg["pct_of_lung_area"],
            "data-centroid": f"{v['centroid_x']},{v['centroid_y']}",
            "data-bbox": f"{v['bbox_x']},{v['bbox_y']},{v['bbox_w']},{v['bbox_h']}",
            "data-grey-before": reg["mean_grey_before"], "data-grey-after": reg["mean_grey_after"],
            "data-grey-delta": reg["mean_grey_delta"],
        }
        out.append("<path " + " ".join(f'{k}="{escape(str(val))}"' for k, val in attrs.items()) + ">"
                   f"<title>{escape(reg['zone'])} {escape(reg['patient_side'])} lung: {reg['pct_of_lung_area']}% of lung, "
                   f"+{reg['mean_grey_delta']} grey</title></path>")
        n = reg["id"].split("-")[1]
        cx, cy = v["centroid_x"], v["centroid_y"]
        rr = fs * 1.3
        out.append(f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="{rr:.0f}" fill="#fde047"/>'
                   f'<text x="{cx:.0f}" y="{cy + fs * 0.45:.0f}" font-size="{fs * 1.3:.0f}" font-weight="700" text-anchor="middle" fill="#111">{n}</text>')
    out.append("</g></g>")

    # Panel 4: the follow-up (T2) as an F13 thorax drawing, with the measured change drawn on its lungs
    if f13_svg:
        overlay = r.get("f13_overlay")
        markup, (vx, vy, vw, vh) = f13_lungs_group(f13_svg, overlay[0] if overlay else None)
        s = min(W / vw, H / vh)
        tx, ty = ox(3) + (W - vw * s) / 2, head + (H - vh * s) / 2
        sub = ("illustration · change placed by matching each lung's box, approximate" if overlay
               else "illustration · could not find the lungs in the drawing, change not drawn")
        out.append(_panel_title(ox(3), fs * 1.3, fs, "4 · New image on F13 thorax: what changed", sub))
        out.append(f'<rect x="{ox(3)}" y="{head:.0f}" width="{W}" height="{H}" fill="#fff" stroke="#ddd"/>'
                   f'<g id="panel-f13-delta" data-prompt="{escape(f13_prompt or "")}" '
                   f'transform="translate({tx:.1f},{ty:.1f}) scale({s:.4f}) translate({-vx},{-vy})">{markup}</g>')

    # Footer: summary + table (values also live in <metadata> and data-* attributes)
    y = head + H + fs * 2.2
    out.append(f'<g id="summary" font-size="{fs:.0f}" fill="#111">')
    out.append(f'<text x="0" y="{y:.0f}" font-weight="600">In plain words</text>')
    for line in summary:
        y += fs * 1.6
        out.append(f'<text x="0" y="{y:.0f}">• {escape(line)}</text>')
    out.append("</g>")
    y += fs * 2.4
    cols = [0, W * 0.5, W * 0.85, W * 1.1, W * 1.35]
    out.append(f'<g id="metrics-table" font-size="{fs * 0.9:.0f}" fill="#222">')
    for i, row in enumerate(table):
        for x, cell in zip(cols, row):
            weight = ' font-weight="600"' if i == 0 else ""
            out.append(f'<text x="{x:.0f}" y="{y:.0f}"{weight}>{escape(cell)}</text>')
        y += fs * 1.5
    out.append("</g>")
    out.append(f'<text x="0" y="{y + fs:.0f}" font-size="{fs * 0.8:.0f}" fill="#777">{escape(m["disclaimer"])} '
               f'Orientation assumed: {escape(m["orientation_assumption"])}.</text>')
    out.append("</svg>")
    return "".join(out)


def write_report(path: Path, m: dict, files: list[str]) -> None:
    L = []
    L.append("# AnatoVector comparison report\n")
    L.append(f"> {m['disclaimer']}\n")
    L.append(f"- Baseline: `{m['baseline']['file']}`")
    L.append(f"- Follow-up: `{m['followup']['file']}`" + (" (**synthetic**)" if m["followup"]["synthetic"] else ""))
    L.append(f"- Orientation: {m['orientation_assumption']}")
    L.append(f"- Registration: ECC correlation {m['registration'].get('correlation', 'n/a')}, "
             f"translation {m['registration']['translation_px']} px")
    L.append(f"- Units: {m['units']}\n")
    L.append("## In plain words\n")
    L += [f"- {s}" for s in plain_summary(m)]
    L.append("\n## Lungs: before vs after\n")
    t = _metrics_table(m)
    L.append("| " + " | ".join(t[0]) + " |")
    L.append("|" + "---|" * len(t[0]))
    L += ["| " + " | ".join(r) + " |" for r in t[1:]]
    L.append("\n## Regions that became whiter\n")
    if m["opacity_regions"]:
        L.append("| # | Lung (patient) | Zone | Area px² | % of lung | Grey before → after | Δ mean / max | Centroid (x, y) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r in m["opacity_regions"]:
            v = r["vector"]
            L.append(f"| {r['id'].split('-')[1]} | {r['patient_side']} | {r['zone']} | {v['area_px']:,.0f} | {r['pct_of_lung_area']} | "
                     f"{r['mean_grey_before']} → {r['mean_grey_after']} | +{r['mean_grey_delta']} / +{r['max_grey_delta']} | "
                     f"{v['centroid_x']:.0f}, {v['centroid_y']:.0f} |")
    else:
        L.append("None above the threshold.")
    if m["validation_against_ground_truth"]:
        v = m["validation_against_ground_truth"]
        L.append(f"\n## Validation (synthetic ground truth)\n\nDice {v['dice']}, IoU {v['iou']} against `{v['ground_truth']}`. {v['note']}")
    L.append("\n## Files\n")
    L += [f"- `{f}`" for f in files]
    L.append("\nHow every number is computed: see `docs/PIPELINE.md`.")
    path.write_text("\n".join(L) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anatovector.compare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("followup", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=ROOT / "output")
    ap.add_argument("--threshold", type=float, default=15.0, help="grey-level increase that counts as 'whiter' (default 15)")
    ap.add_argument("--no-f13", action="store_true", help="skip the F13 thorax drawing (panel 4)")
    ap.add_argument("--language", default="en")
    ap.add_argument("--no-summary", action="store_true", help="skip the Gemini text summaries (lay + clinician)")
    ap.add_argument("--no-voice", action="store_true", help="skip the Gradium audio of the lay summary")
    args = ap.parse_args(argv)
    for p in (args.baseline, args.followup):
        if not p.exists():
            ap.error(f"not found: {p}")

    t0 = time.time()
    print("[1/4] Registering, vectorizing and diffing ...")
    r = compare(args.baseline, args.followup, args.threshold)
    m = r["metrics"]
    print(f"      registration corr={m['registration'].get('correlation')}, regions found: {len(r['regions'])}")
    if m["validation_against_ground_truth"]:
        print(f"      vs synthetic ground truth: Dice {m['validation_against_ground_truth']['dice']}")

    f13_svg = f13_prompt = None
    if not args.no_f13:
        f13_prompt = THORAX_PROMPT
        print(f"[2/4] F13 thorax drawing: {f13_prompt!r}")
        try:
            f13_svg = generate_svg(f13_prompt, language=args.language).svg
        except F13Error as e:
            print(f"      F13 failed, continuing without it: {e}", file=sys.stderr)
    else:
        print("[2/4] F13 skipped")
    overlay = delta_on_f13(f13_svg, r) if f13_svg else None
    r["f13_overlay"] = overlay
    if f13_svg:
        print("      change drawn on the F13 lungs" if overlay else "      could not find lungs in the F13 drawing; showing it without the change")
    m["f13"] = {"prompt": f13_prompt, "ok": f13_svg is not None,
                "delta_overlay": overlay[1] if overlay else None,
                "note": "F13 draws a generic thorax from text; the measured change is mapped onto its lungs per lung "
                        "(bounding box to bounding box). Position is approximate; all values come from the X-rays."}

    print("[3/4] Writing SVGs ...")
    out = args.out / f"compare-{args.baseline.stem}-vs-{args.followup.stem}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.svg").write_text(build_compare_svg(r, f13_svg, f13_prompt))
    W, H = r["base"].width, r["base"].height
    head = f'<svg xmlns="{SVG_NS}" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#000"/>'
    (out / "baseline_trace.svg").write_text(head + _layer_xml(r["base_tones"]) + _layer_xml(r["base_lungs"]) + "</svg>")
    (out / "followup_trace.svg").write_text(head + _layer_xml(r["fol_tones"]) + _layer_xml(r["fol_lungs"]) + "</svg>")
    diff_paths = "".join(
        f'<path id="{g["id"]}" d="{g["d"]}" fill="#dc2626" fill-opacity="0.5" stroke="#fde047" stroke-width="4" '
        f'data-area-px="{g["vector"]["area_px"]}" data-zone="{g["zone"]}" data-patient-side="{g["patient_side"]}" '
        f'data-grey-delta="{g["mean_grey_delta"]}"/>' for g in r["regions"])
    (out / "diff_overlay.svg").write_text(
        f'<svg xmlns="{SVG_NS}" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
        + _layer_xml(r["iso_layer"]) + _layer_xml(r["base_lungs"]) + _layer_xml(r["fol_lungs"]) + diff_paths + "</svg>")
    if f13_svg:
        (out / "f13_lungs.svg").write_text(f13_svg)
        markup, (vx, vy, vw, vh) = f13_lungs_group(f13_svg, overlay[0] if overlay else None)
        (out / "f13_delta.svg").write_text(
            f'<svg xmlns="{SVG_NS}" width="{vw:.0f}" height="{vh:.0f}" viewBox="{vx} {vy} {vw} {vh}">'
            f'<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" fill="#fff"/>{markup}</svg>')

    print("[4/4] Writing metrics.json and report.md ...")
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    extra = [] if args.no_summary else ["summary_lay.md", "summary_clinician.md", "llm_log.json"]
    if extra and not args.no_voice:
        extra += ["summary_lay.wav", "voice_log.json"]
    files = sorted([p.name for p in out.iterdir()] + ["report.md"] + extra)
    write_report(out / "report.md", m, files)

    if args.no_summary:
        print("[+]   Gemini summaries skipped (--no-summary)")
    else:
        print("[+]   Gemini summaries (prompts in anatovector/prompts/, full log in llm_log.json) ...")
        try:
            summarize_dir(out, language=args.language)
        except SummaryError as e:
            print(f"      Gemini failed, continuing without summaries: {e}", file=sys.stderr)

    lay = out / "summary_lay.md"
    if args.no_voice:
        print("[+]   Gradium audio skipped (--no-voice)")
    elif lay.exists():
        print("[+]   Gradium audio of the lay summary (only its text is sent) ...")
        try:
            log = speak(markdown_to_speech(lay.read_text()), out / "summary_lay.wav",
                        VOICES.get(args.language, VOICES["en"]))
            (out / "voice_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
            print(f"      {log['audio_seconds']} s audio in {log['seconds']} s")
        except (VoiceError, OSError, ValueError) as e:
            print(f"      Gradium failed, continuing without audio: {e}", file=sys.stderr)

    print(f"Done in {time.time() - t0:.0f}s -> {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name:22} {f.stat().st_size / 1024:8.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
