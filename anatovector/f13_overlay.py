"""Draw the measured change onto the lungs in F13's thorax drawing.

F13 is text-in / SVG-out, so it cannot draw the patient's lungs. Instead we:

1. ask F13 for a front-view drawing of the thorax (``THORAX_PROMPT``);
2. find the lung shapes in its SVG. F13 labels every component with a comment
   (``<!--lung-->``, ``<!--trachea-->``, ...) and uses absolute coordinates;
3. split them into the image-left and image-right lung and build a silhouette
   mask for each;
4. map each X-ray lung onto the matching F13 lung by bounding box
   (x and y scaled separately), i.e. "the same relative place in that lung";
5. warp the brightness-increase map and the measured regions with that map,
   clip them to the F13 lung silhouettes and trace them back into SVG paths.

The result is an illustration of the follow-up (T2) with the change drawn on
it. The position is approximate (box-to-box mapping), so the panel says so.
All numbers still come from the X-ray paths, never from this drawing.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from html import escape

import cv2
import numpy as np

from .compose import _viewbox, sanitize_svg
from .measure import rasterize_d
from .xray import _contours_to_d

THORAX_PROMPT = ("labelled textbook diagram of the human thorax, anterior view, "
                 "showing the rib cage, clavicles, both lungs, the heart and the diaphragm")
CANVAS = 1024  # raster size (longest side) used to map and clip in F13 coordinates
_LUNG_LABEL = re.compile(r"\b(lungs?|lobes?)\b", re.I)  # "left lung", "right upper lobe", ...
_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# ------------------------------------------------------------------ SVG path -> polygons


def _bezier(p0, pts, n=8):
    """Sample a quadratic/cubic Bézier (control points `pts` after p0) into n points."""
    t = np.linspace(0, 1, n + 1)[1:, None]
    P = [np.asarray(p0)] + [np.asarray(p) for p in pts]
    if len(P) == 3:
        return (1 - t) ** 2 * P[0] + 2 * (1 - t) * t * P[1] + t ** 2 * P[2]
    return (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]


def path_to_polys(d: str) -> list[np.ndarray]:
    """Flatten an SVG path (all commands, absolute or relative) into closed polygons."""
    toks = _TOKEN.findall(d)
    polys, cur, pos, start, cmd, i = [], [], np.zeros(2), np.zeros(2), "M", 0
    last_ctrl = None

    def num():
        nonlocal i
        v = float(toks[i]); i += 1
        return v

    def pt(rel):
        x, y = num(), num()
        return pos + (x, y) if rel else np.array([x, y])

    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]; i += 1
        rel, C = cmd.islower(), cmd.upper()
        if C == "Z":
            if len(cur) >= 3:
                polys.append(np.array(cur))
            cur, pos, last_ctrl = [], start.copy(), None
            continue
        if C == "M":
            if len(cur) >= 3:
                polys.append(np.array(cur))
            pos = pt(rel); start = pos.copy(); cur = [pos.copy()]
            cmd = "l" if rel else "L"  # implicit lineto after moveto
        elif C == "L":
            pos = pt(rel); cur.append(pos.copy())
        elif C == "H":
            x = num(); pos = np.array([pos[0] + x if rel else x, pos[1]]); cur.append(pos.copy())
        elif C == "V":
            y = num(); pos = np.array([pos[0], pos[1] + y if rel else y]); cur.append(pos.copy())
        elif C in "CSQT":
            if C == "C":
                ctrl = [pt(rel), pt(rel)]
            elif C == "Q":
                ctrl = [pt(rel)]
            else:  # S / T reflect the previous control point
                refl = 2 * pos - last_ctrl if last_ctrl is not None else pos.copy()
                ctrl = [refl, pt(rel)] if C == "S" else [refl]
            end = pt(rel)
            cur.extend(_bezier(pos, ctrl + [end]))
            last_ctrl, pos = ctrl[-1], end
            continue
        elif C == "A":  # arcs: approximate by the end point
            for _ in range(5):
                num()
            pos = pt(rel); cur.append(pos.copy())
        last_ctrl = None
    if len(cur) >= 3:
        polys.append(np.array(cur))
    return polys


# ------------------------------------------------------------------ find F13's lungs


def find_lungs(svg_text: str) -> dict | None:
    """Return {"image-left": [polys], "image-right": [polys], "viewbox": ...} or None."""
    root = ET.fromstring(svg_text.strip(), parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    polys: list[np.ndarray] = []

    def walk(el, label, transformed):
        for ch in el:
            if ch.tag is ET.Comment:
                label = (ch.text or "").strip()
                continue
            tr = transformed or bool(ch.get("transform"))
            if ch.tag.split("}")[-1] == "path":
                if label and _LUNG_LABEL.search(label):
                    if tr:
                        raise ValueError("transformed lung path")
                    polys.extend(path_to_polys(ch.get("d", "")))
            else:
                walk(ch, label, tr)

    try:
        walk(root, "", bool(root.get("transform")))
    except (ValueError, IndexError):
        return None
    if not polys:
        return None
    allp = np.vstack(polys)
    mid = (allp[:, 0].min() + allp[:, 0].max()) / 2
    sides = {"image-left": [p for p in polys if p[:, 0].mean() < mid],
             "image-right": [p for p in polys if p[:, 0].mean() >= mid]}
    if not sides["image-left"] or not sides["image-right"]:
        return None
    return {**sides, "viewbox": _viewbox(root)}


def _silhouette(polys: list[np.ndarray], k: float, origin, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round((p - origin) * k).astype(np.int32) for p in polys], 1)
    # Close the thin notches the bronchus cut-outs leave at the hilum, then fill holes.
    ks = max(3, int(CANVAS * 0.03) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(shape, np.uint8)
    cv2.drawContours(out, cs, -1, 1, cv2.FILLED)  # fills the white bronchus cut-outs too
    return out


# ------------------------------------------------------------------ map the change


def delta_on_f13(f13_svg: str, r: dict) -> tuple[str, dict] | None:
    """Overlay markup in F13 viewBox coordinates + info, or None if F13's lungs can't be found."""
    lungs = find_lungs(f13_svg)
    if not lungs:
        return None
    vx, vy, vw, vh = lungs["viewbox"]
    k = CANVAS / max(vw, vh)
    cw, ch = int(round(vw * k)), int(round(vh * k))
    origin = np.array([vx, vy])

    delta, sc, thr = r["delta"], r["work_scale"], r["metrics"]["diff"]["threshold_grey"]
    gh, gw = delta.shape
    region_ids = np.zeros((gh, gw), np.uint8)  # 0 = none, i = opacity-i
    for i, reg in enumerate(r["regions"], start=1):
        region_ids[rasterize_d(reg["d"], gw, gh, sc) > 0] = i

    warped = np.zeros((ch, cw), np.float32)
    warped_ids = np.zeros((ch, cw), np.uint8)
    f13_mask = np.zeros((ch, cw), np.uint8)
    mapping = {}
    for side in ("image-left", "image-right"):
        sil = _silhouette(lungs[side], k, origin, (ch, cw))
        f13_mask |= sil
        xm = r["lung_masks"].get(side)
        if xm is None or not xm.any():
            continue
        x0, y0, w0, h0 = cv2.boundingRect(xm.astype(np.uint8))
        x1, y1, w1, h1 = cv2.boundingRect(sil)
        sx, sy = w1 / w0, h1 / h0
        A = np.float32([[sx, 0, x1 - x0 * sx], [0, sy, y1 - y0 * sy]])
        own = cv2.dilate(xm.astype(np.uint8), np.ones((7, 7), np.uint8))
        wd = cv2.warpAffine((delta * own).astype(np.float32), A, (cw, ch), flags=cv2.INTER_LINEAR)
        wi = cv2.warpAffine(region_ids * own, A, (cw, ch), flags=cv2.INTER_NEAREST)
        warped = np.maximum(warped, wd * sil)
        warped_ids = np.where(sil > 0, np.maximum(warped_ids, wi), warped_ids)
        mapping[side] = {"xray_bbox_px": [round(v * sc, 1) for v in (x0, y0, w0, h0)],
                         "f13_bbox": [round(v / k + o, 1) for v, o in zip((x1, y1, w1, h1), (vx, vy, 0, 0))],
                         "f13_units_per_xray_px": [round(sx / (k * sc), 4), round(sy / (k * sc), 4)]}

    # Everything below is drawn on the canvas grid; the wrapping <g> maps it back to F13 units.
    min_area = 0.002 * f13_mask.sum()
    out = []
    for lvl, op in ((thr, 0.35), (2 * thr, 0.5), (3 * thr, 0.65)):
        cs, _ = cv2.findContours(((warped > lvl) & (f13_mask > 0)).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        d = _contours_to_d(cs, 1.0, eps_px=1.2, min_area=min_area / 4)
        if d:
            out.append(f'<path d="{d}" fill="#dc2626" fill-opacity="{op}" fill-rule="evenodd" data-delta-min="{lvl:g}"/>')
    badge = CANVAS * 0.028
    for i, reg in enumerate(r["regions"], start=1):
        cs, _ = cv2.findContours((warped_ids == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cs = [c for c in cs if cv2.contourArea(c) >= min_area]
        if not cs:
            continue
        d = _contours_to_d(cs, 1.0, eps_px=1.2)
        M = cv2.moments(max(cs, key=cv2.contourArea))
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        out.append(f'<path id="f13-{reg["id"]}" d="{d}" fill="none" stroke="#ca8a04" stroke-width="{CANVAS * 0.004:.1f}" '
                   f'data-zone="{reg["zone"]}" data-patient-side="{reg["patient_side"]}" data-pct-of-lung="{reg["pct_of_lung_area"]}">'
                   f'<title>{escape(reg["zone"])} {escape(reg["patient_side"])} lung: whiter than before</title></path>'
                   f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="{badge:.0f}" fill="#fde047" stroke="#111" stroke-width="2"/>'
                   f'<text x="{cx:.0f}" y="{cy + badge * 0.38:.0f}" font-size="{badge * 1.1:.0f}" font-weight="700" '
                   f'text-anchor="middle" fill="#111" font-family="Helvetica, Arial, sans-serif">{i}</text>')

    markup = (f'<g id="f13-delta" data-provenance="source_derived_mapped" '
              f'transform="translate({vx},{vy}) scale({1 / k:.6f})">{"".join(out)}</g>')
    info = {"method": "per-lung bounding-box map from baseline X-ray lungs onto F13 lung silhouettes "
                      "(found via F13 '<!--lung-->' component labels); approximate position",
            "lungs": mapping}
    return markup, info


def f13_lungs_group(f13_svg: str, overlay: str | None, prefix: str = "f13-") -> tuple[str, tuple]:
    """F13 drawing, faded to grey so the change stands out, plus the overlay. Returns (markup, viewBox)."""
    root = sanitize_svg(f13_svg, prefix)
    inner = "".join(ET.tostring(c, encoding="unicode") for c in root)
    markup = (f'<filter id="{prefix}fade"><feColorMatrix type="saturate" values="0.12"/></filter>'
              f'<g id="{prefix}illustration" data-provenance="illustrative" filter="url(#{prefix}fade)" opacity="0.55">{inner}</g>'
              + (overlay or ""))
    return markup, _viewbox(root)
