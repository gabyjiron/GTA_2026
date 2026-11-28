# AnatoVector comparison report

> Educational visualization, not a diagnosis. Values are image measurements in pixels, not clinical measurements. A clinician interprets the X-rays.

- Baseline: `example-pair-baseline.png`
- Follow-up: `example-pair-followup.png` (**synthetic**)
- Orientation: standard frontal display: image-left = patient's right
- Registration: ECC correlation 0.9803, translation [-1.6, -6.1] px
- Units: {'length': 'px (baseline image)', 'area': 'px^2', 'grey': '0-255 after brightness matching', 'calibrated': False}

## In plain words

- Area 1: the lower part of the right lung looks whiter (denser) than before. It covers about 54% of that lung on the image.
- The dark, air-filled part of the right lung went from about 98% to 58% of the lung.
- On an X-ray, air looks dark and fluid or tissue looks white. Your doctor explains what this means for you.

## Lungs: before vs after

| Measurement | Lung | Before | After | Change |
|---|---|---|---|---|
| Aerated lung area (px²) | right (image-left) | 916,752 | 533,936 | -41.8% |
| Air-filled (dark) share | right (image-left) | 97.7% | 57.5% | -40.2 pts |
| Mean brightness (0-255) | right (image-left) | 72.8 | 104.5 | +31.7 |
| Outline overlap (IoU) | right (image-left) |  |  | 0.568 |
| Aerated lung area (px²) | left (image-right) | 778,319 | 775,190 | -0.4% |
| Air-filled (dark) share | left (image-right) | 98.2% | 98.4% | +0.2 pts |
| Mean brightness (0-255) | left (image-right) | 75.0 | 73.2 | -1.8 |
| Outline overlap (IoU) | left (image-right) |  |  | 0.991 |

## Regions that became whiter

| # | Lung (patient) | Zone | Area px² | % of lung | Grey before → after | Δ mean / max | Centroid (x, y) |
|---|---|---|---|---|---|---|---|
| 1 | right | lower | 494,149 | 53.9 | 80.3 → 138.8 | +58.3 / +100.6 | 646, 1323 |

## Validation (synthetic ground truth)

Dice 0.959, IoU 0.922 against `synthetic_pneumonia_image-left_lower_groundtruth.png`. Synthetic ground truth: measures whether the pipeline finds the change we inserted.

## Files

- `baseline_trace.svg`
- `compare.svg`
- `diff_overlay.svg`
- `f13_explainer.svg`
- `followup_trace.svg`
- `metrics.json`
- `report.md`

How every number is computed: see `docs/PIPELINE.md`.
