"""Local, deterministic vectorization of a chest X-ray.

Everything here is *source-derived*: paths are traced from the input pixels
and written in the ORIGINAL image's pixel coordinates, so they overlay the
original exactly. Nothing is generated or invented.

The lung segmentation is a classical heuristic (threshold + morphology), good
enough for a hackathon demo on a clean PA film. It is NOT validated and must be
labelled as such. Swap in a pretrained model (e.g. torchxrayvision) later by
replacing ``segment_lungs``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

WORK_MAX_SIDE = 1024  # processing resolution; output is rescaled to original pixels


@dataclass
class XrayImage:
    path: Path
    original: np.ndarray  # uint8 grayscale at original resolution
    work: np.ndarray  # uint8 grayscale, CLAHE-enhanced, at working resolution
    scale: float  # original_px = work_px * scale
    meta: dict = field(default_factory=dict)

    @property
    def width(self) -> int:
        return self.original.shape[1]

    @property
    def height(self) -> int:
        return self.original.shape[0]


@dataclass
class Layer:
    id: str
    title: str
    provenance: str  # source_derived | illustrative
    method: str
    paths: list[dict]  # each: {"d": str, "fill": str, "stroke": str, ...}
    review_status: str = "unreviewed"


# ---------------------------------------------------------------- loading


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, (0.5, 99.5))
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    return (arr * 255).astype(np.uint8)


def load_xray(path: str | Path) -> XrayImage:
    """Load PNG/JPEG/TIFF or DICOM into grayscale. DICOM is decoded locally."""
    path = Path(path)
    meta: dict = {"source_file": path.name}

    if path.suffix.lower() in {".dcm", ".dicom"}:
        import pydicom

        ds = pydicom.dcmread(path)
        img = _to_uint8(ds.pixel_array)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img = 255 - img  # make bone bright, air dark
        # Keep only non-identifying technical metadata.
        meta.update(
            {
                "format": "dicom",
                "projection": str(getattr(ds, "ViewPosition", "unknown") or "unknown"),
                "pixel_spacing_mm": [float(x) for x in getattr(ds, "PixelSpacing", [])] or None,
            }
        )
    else:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise SystemExit(f"Could not read image: {path}")
        if raw.ndim == 3:
            raw = cv2.cvtColor(raw[..., :3], cv2.COLOR_BGR2GRAY)
        img = raw if raw.dtype == np.uint8 else _to_uint8(raw)
        meta.update({"format": path.suffix.lower().lstrip("."), "projection": "unknown", "pixel_spacing_mm": None})

    return prepare(img, meta, path)


def prepare(img: np.ndarray, meta: dict | None = None, path: str | Path = "<array>") -> XrayImage:
    """Build an XrayImage from a uint8 grayscale array (e.g. a registered follow-up)."""
    meta = dict(meta or {})
    h, w = img.shape
    scale = max(h, w) / WORK_MAX_SIDE if max(h, w) > WORK_MAX_SIDE else 1.0
    work = cv2.resize(img, (round(w / scale), round(h / scale)), interpolation=cv2.INTER_AREA) if scale != 1 else img.copy()
    work = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(work)
    meta.update({"width": w, "height": h, "work_scale": scale})
    return XrayImage(path=Path(path), original=img, work=work, scale=scale, meta=meta)


# ---------------------------------------------------------------- contours -> SVG paths


def _contours_to_d(contours, scale: float, eps_px: float = 1.2, min_area: float = 12.0) -> str:
    parts = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        c = cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2) * scale
        if len(c) < 3:
            continue
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in c)
        parts.append(f"M{pts}Z")
    return "".join(parts)


def trace_tones(x: XrayImage, levels: int = 6, blur: int = 3) -> Layer:
    """Posterize the X-ray into `levels` tone bands and trace each as a path.

    Bands are stacked darkest -> brightest; each path is everything at or above
    its threshold, so the stack reproduces the image as a vector tone map.
    """
    img = cv2.GaussianBlur(x.work, (blur * 2 + 1, blur * 2 + 1), 0) if blur else x.work
    thresholds = np.linspace(0, 255, levels + 1)[1:-1]
    paths = []
    for i, t in enumerate(thresholds, start=1):
        mask = (img >= t).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        d = _contours_to_d(contours, x.scale)
        if d:
            g = int(round(255 * i / (levels - 1)))
            paths.append({"d": d, "fill": f"rgb({g},{g},{g})", "fill-rule": "evenodd", "data-threshold": int(t)})
    return Layer(
        id="xray-tones",
        title=f"X-ray tone trace ({levels} levels)",
        provenance="source_derived",
        method=f"CLAHE + Gaussian blur + {levels}-level threshold contours (OpenCV), Douglas-Peucker 1.2px",
        paths=paths,
    )


def trace_edges(x: XrayImage, low: int = 30, high: int = 90) -> Layer:
    """Line-art layer: Canny edges traced as open polylines (ribs, clavicles, borders)."""
    img = cv2.GaussianBlur(x.work, (5, 5), 0)
    edges = cv2.Canny(img, low, high)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    parts = []
    for c in contours:
        if cv2.arcLength(c, False) < 40:
            continue
        c = cv2.approxPolyDP(c, 1.5, False).reshape(-1, 2) * x.scale
        parts.append("M" + " ".join(f"{px:.1f},{py:.1f}" for px, py in c))
    return Layer(
        id="xray-edges",
        title="X-ray edge line art",
        provenance="source_derived",
        method=f"Canny({low},{high}) edges, contours >= 40px, Douglas-Peucker 1.5px",
        paths=[{"d": "".join(parts), "fill": "none", "stroke": "#1d4ed8", "stroke-width": "2"}] if parts else [],
    )


def segment_lungs(x: XrayImage) -> tuple[Layer, np.ndarray]:
    """Heuristic lung-field segmentation for a frontal (PA/AP) chest film.

    Lungs are the large dark regions INSIDE the body: threshold dark pixels,
    drop anything touching the image border (outside air), keep the two largest
    remaining blobs, then smooth.
    """
    img = cv2.GaussianBlur(x.work, (7, 7), 0)
    h, w = img.shape
    _, dark = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    candidates = []
    for i in range(1, n):
        x0, y0, bw, bh, area = stats[i]
        touches_border = x0 <= 1 or y0 <= 1 or x0 + bw >= w - 1 or y0 + bh >= h - 1
        if not touches_border and area > 0.01 * h * w:
            candidates.append((area, i))
    keep = [i for _, i in sorted(candidates, reverse=True)[:2]]

    mask = np.isin(labels, keep).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    # Fill internal holes (vessels / hila read as bright spots inside the field).
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, contours, -1, 1, thickness=cv2.FILLED)

    # Order left-to-right in the image (image-left = patient's right on a PA film).
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])
    names = ["lung-image-left", "lung-image-right"]
    paths = []
    for name, c in zip(names, contours):
        d = _contours_to_d([c], x.scale, eps_px=2.0)
        if d:
            paths.append({"id": name, "d": d, "fill": "#38bdf8", "fill-opacity": "0.25", "stroke": "#0284c7", "stroke-width": "4"})
    layer = Layer(
        id="lungs",
        title="Lung fields (heuristic segmentation)",
        provenance="source_derived",
        method="Otsu dark threshold, border-touching blobs removed, 2 largest kept, morphological close + fill",
        paths=paths,
    )
    return layer, mask


def body_outline(x: XrayImage) -> Layer:
    """Outer soft-tissue silhouette: everything brighter than the background air."""
    img = cv2.GaussianBlur(x.work, (9, 9), 0)
    # Otsu would split lung vs tissue; use a low cut just above the background air.
    t =max(10, int(np.percentile(img, 5)) + 15)
    body = (img > t).astype(np.uint8)
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:1]
    d = _contours_to_d(contours, x.scale, eps_px=2.5)
    return Layer(
        id="body-outline",
        title="Body silhouette",
        provenance="source_derived",
        method=f"Background threshold at {t}, morphological close, largest external contour",
        paths=[{"d": d, "fill": "none", "stroke": "#f59e0b", "stroke-width": "5"}] if d else [],
    )
