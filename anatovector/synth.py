"""Create a SYNTHETIC "pneumonia" follow-up from a normal chest X-ray.

Why synthetic?
    For the demo we need a "before / after" pair of the SAME chest, so the
    difference is only the disease. Real pneumonia datasets (e.g. RSNA, the
    Kermany pediatric set) contain different patients and need licences and
    registration. Starting from one film and adding a known opacity also gives
    us ground truth: we know exactly where the change is, so we can check that
    the comparison finds it.

What it does (lobar consolidation, the classic textbook pneumonia look):
    1. Segment the lungs of the baseline film.
    2. Pick one lung (default: image-left = patient's RIGHT on a standard PA
       film) and a zone (default: lower third -> "right lower lobe").
    3. Build a soft, patchy opacity field: a vertical ramp (dense at the base,
       fading upwards) x multi-scale random noise (patchiness), clipped to the
       lung and feathered at the edges.
    4. Brighten the film there towards soft-tissue density:
           out = img + severity * field * (soft_tissue - img)
       (consolidated lung = air replaced by fluid -> whiter on X-ray).
    5. Burn "SYNTHETIC" into a corner and write a sidecar JSON with the
       parameters and the ground-truth mask.

This is NOT a medical simulation. It only imitates the visual appearance
for software testing and education. Never present it as a real patient image.

    uv run python -m anatovector.synth samples/chest_xray_pa.png
    uv run python -m anatovector.synth base.png --side image-right --zone middle --severity 0.6 --seed 7
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .xray import load_xray, segment_lungs

ZONES = {"upper": (0.0, 0.40), "middle": (0.30, 0.70), "lower": (0.55, 1.0)}
SOFT_TISSUE = 225.0  # target grey level of fluid-filled lung (0-255)


def _noise(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Multi-scale smooth noise in [0, 1] (cheap fractal / 'cloud' texture)."""
    h, w = shape
    acc = np.zeros(shape, np.float32)
    for cell, weight in ((160, 0.5), (70, 0.35), (30, 0.15)):
        small = rng.standard_normal((max(2, h // cell), max(2, w // cell))).astype(np.float32)
        acc += weight * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    acc -= acc.min()
    return acc / max(acc.max(), 1e-6)


def make_pneumonia(
    img: np.ndarray,
    lung_mask: np.ndarray,
    *,
    side: str = "image-left",
    zone: str = "lower",
    severity: float = 0.7,
    seed: int = 13,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (synthetic_image, ground_truth_mask, params). All arrays at img resolution."""
    rng = np.random.default_rng(seed)
    h, w = img.shape

    # Choose the lung: connected components of the mask, ordered left -> right.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(lung_mask.astype(np.uint8), 8)
    comps = sorted(range(1, n), key=lambda i: stats[i][0])
    if len(comps) < 2:
        raise SystemExit("Need two lung fields in the baseline to place the opacity.")
    lung = (labels == comps[0 if side == "image-left" else -1]).astype(np.float32)

    ys = np.where(lung.any(axis=1))[0]
    y0, y1 = ys.min(), ys.max()
    lh = y1 - y0
    z0, z1 = ZONES[zone]
    top, bottom = y0 + z0 * lh, y0 + z1 * lh

    # Soft band: rises at `top`, falls after `bottom` (sigmoids, width ~6% of lung height).
    yy = np.arange(h, dtype=np.float32)[:, None]
    k = 0.06 * lh
    band = 1 / (1 + np.exp(-(yy - top) / k)) * (1 / (1 + np.exp((yy - bottom) / k)))
    band = np.broadcast_to(band, (h, w))

    patchy = _noise((h, w), rng)
    field = band * np.clip(0.35 + 0.9 * patchy, 0, 1)

    # Keep it inside the lung with feathered edges (blurred mask).
    feather = max(3, int(0.025 * max(h, w))) | 1
    soft_lung = cv2.GaussianBlur(lung, (feather * 2 + 1, feather * 2 + 1), 0)
    field *= soft_lung

    out = img.astype(np.float32)
    out += severity * field * (SOFT_TISSUE - out)
    out += rng.normal(0, 2.0, out.shape) * (field > 0.05)  # keep film grain in the opacity
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Ground truth: where we changed the image noticeably.
    gt = ((severity * field * (SOFT_TISSUE - img.astype(np.float32))) > 12).astype(np.uint8)

    # Burn in a visible watermark (top-left, outside the lungs).
    fs = h / 900
    cv2.putText(out, "SYNTHETIC - NOT A PATIENT IMAGE", (int(0.02 * w), int(0.05 * h)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, 200, max(1, int(2 * fs)), cv2.LINE_AA)

    params = {"side": side, "zone": zone, "severity": severity, "seed": seed,
              "soft_tissue_level": SOFT_TISSUE, "zone_fraction_of_lung_height": [z0, z1],
              "ground_truth_area_px": int(gt.sum())}
    return out, gt, params


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anatovector.synth", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=Path, help="normal chest X-ray (PNG/JPEG/DICOM)")
    ap.add_argument("-o", "--out", type=Path, help="output PNG (default: samples/synthetic_pneumonia_<side>_<zone>.png)")
    ap.add_argument("--side", choices=["image-left", "image-right"], default="image-left",
                    help="image-left = patient's right on a standard PA film (default)")
    ap.add_argument("--zone", choices=list(ZONES), default="lower")
    ap.add_argument("--severity", type=float, default=0.7, help="0..1, how opaque the consolidation is")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)

    x = load_xray(args.baseline)
    _, mask_work = segment_lungs(x)
    mask = cv2.resize(mask_work, (x.width, x.height), interpolation=cv2.INTER_NEAREST)

    out_img, gt, params = make_pneumonia(x.original, mask, side=args.side, zone=args.zone,
                                         severity=args.severity, seed=args.seed)

    out = args.out or args.baseline.parent / f"synthetic_pneumonia_{args.side}_{args.zone}.png"
    cv2.imwrite(str(out), out_img)
    cv2.imwrite(str(out.with_name(out.stem + "_groundtruth.png")), gt * 255)
    sidecar = {
        "synthetic": True,
        "warning": "Synthetic image for software testing and education. Not a real patient. Not a medical simulation.",
        "derived_from": args.baseline.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "finding_simulated": "lobar consolidation (pneumonia-like opacity)",
        "params": params,
        "ground_truth_mask": out.stem + "_groundtruth.png",
    }
    out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))
    print(f"Saved {out}\n      {out.with_suffix('.json').name}, {out.stem}_groundtruth.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
