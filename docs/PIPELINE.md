# AnatoVector pipeline: how it works, step by step

This guide explains everything the code in `anatovector/` does: which commands to run, what happens inside each one, how every number is calculated, and what the outputs mean. Read it top to bottom once and you can rebuild, change or present the whole thing.

> **Scope.** This is an educational visualization prototype, not a diagnostic tool. All values are image measurements in pixels, not clinical measurements. The "pneumonia" image in `samples/` is **synthetic**.

---

## 0. The big picture

```mermaid
flowchart LR
  A[Baseline X-ray<br/>PNG / JPEG / DICOM] --> V1[Vectorize]
  B[Follow-up X-ray] --> R[Register onto baseline] --> V2[Vectorize]
  V1 --> D[Diff inside lungs]
  V2 --> D
  D --> M[Measure vectors]
  M --> S[compare.svg<br/>values in data-* attributes]
  M --> J[metrics.json + report.md]
  M -->|text prompt from findings| F[F13 Espresso API] --> S
  S --> X[extract: read values back from the SVG]
```

There are four commands, one per module:

| Command | What it does | Module |
|---|---|---|
| `python -m anatovector IMAGE` | One X-ray → layered SVG (trace + F13 illustration) | `__main__.py` |
| `python -m anatovector.synth IMAGE` | Makes a synthetic pneumonia version of a normal X-ray | `synth.py` |
| `python -m anatovector.compare BASE FOLLOW` | Compares two X-rays, outputs diff SVG and metrics | `compare.py` |
| `python -m anatovector.extract SVG` | Reads the values back out of an AnatoVector SVG | `extract.py` |

They all build on these shared modules:

| Module | Role |
|---|---|
| `xray.py` | Load images, trace tones/edges/body/lungs into SVG paths |
| `measure.py` | Geometry on SVG paths (area, centroid, bbox, IoU, boundary distance) |
| `compose.py` | Sanitize F13 SVG, lay out panels |
| `f13.py` | F13 Espresso API client |

**Why F13 is not given the X-ray.** The Espresso API is text in, SVG out. It refuses image input (F13 Espresso API docs, page 5). So everything derived from the X-ray is computed locally and is exact to the source pixels. F13 contributes an *illustration* from a text prompt, and the prompt is written from the measured findings. The two are never overlaid, because F13's drawing has no coordinates tied to the patient.

---

## 1. Setup (once)

```sh
cd anatovector-lungs
uv sync                    # installs opencv, numpy, pillow, pydicom, requests, python-dotenv
cp .env.example .env       # then put your key in ESPRESSO_API_KEY=...
```

- Keys expire after **48 hours**. Get a new one from the same page with the same email.
- Check a key: `curl -s -o /dev/null -w "%{http_code}\n" $ESPRESSO_BASE_URL/models -H "Authorization: Bearer $ESPRESSO_API_KEY"` → `200`.
- Every command has `--no-f13` (or works offline) if you don't have a key.

---

## 2. Quick demo (the exact commands used to make the current outputs)

```sh
# 1) synthetic pneumonia from the normal sample film
uv run python -m anatovector.synth samples/chest_xray_pa.png

# 2) compare normal vs pneumonia
uv run python -m anatovector.compare samples/chest_xray_pa.png \
    samples/synthetic_pneumonia_image-left_lower.png

# 3) read the values back out of the SVG
uv run python -m anatovector.extract output/compare-*/compare.svg --csv values.csv
```

Open `output/compare-…/compare.svg` in a browser. Hover a shape to see its tooltip.

---

## 3. Step 1: Loading and vectorizing one X-ray (`xray.py`)

### 3.1 Loading (`load_xray`, `prepare`)
1. **PNG/JPEG/TIFF** are read as grayscale. **DICOM** is decoded locally with `pydicom`:
   - `MONOCHROME1` images are inverted, so bone is always bright and air dark.
   - Only technical metadata is kept: projection and pixel spacing. No names, IDs or dates.
2. A **working copy** is made with its longest side at 1024 px. This keeps processing fast. Its `scale` factor is stored, and every path is multiplied back by `scale`, so **all SVG coordinates are in the original image's pixels**.
3. **CLAHE** (contrast-limited adaptive histogram equalization) evens out contrast on the working copy. It is used for tracing only. Brightness *measurements* use the un-equalized grayscale (see §5.3).

### 3.2 From pixels to paths (`_contours_to_d`)
Every layer is made the same way:
`binary mask → cv2.findContours → Douglas–Peucker simplification (approxPolyDP, ~1–2.5 px) → "M x,y x,y … Z"`

The result is a polygon path in original pixel coordinates.

### 3.3 The layers

| Layer id | How | What it shows |
|---|---|---|
| `xray-tones` | Image cut into N brightness bands (default 6). Each band's "≥ threshold" area becomes one path, stacked dark → bright. | The X-ray itself as a vector tone map |
| `xray-edges` | Canny edge detector → open polylines | Line art: ribs, clavicles, borders (hidden by default) |
| `body-outline` | Threshold just above background air → largest contour | Body silhouette (hidden by default) |
| `lungs` | See below | The two lung fields |

**Lung segmentation (`segment_lungs`)** is a classical heuristic, not an AI model:
1. Blur, then use **Otsu's threshold** to split the image into "dark" and "bright".
2. Throw away dark blobs that **touch the image border**: that is the air outside the body.
3. Keep the **two largest** remaining dark blobs (each > 1% of the image): the lungs.
4. **Morphological close** plus **hole filling** smooth the outline and absorb vessels.
5. The lungs are named by image position (`lung-image-left`, `lung-image-right`).

Important consequence: this finds the **aerated** (dark, air-filled) lung. A lung region filled with fluid turns white and drops out of the outline. In the comparison that's useful: the follow-up outline shrinks exactly where pneumonia is.

Replace this function with a trained model (e.g. `torchxrayvision`) for real-world use. Nothing else needs to change.

### 3.4 Output of the single-image run
`python -m anatovector IMAGE` writes `output/<image>-<time>/`:
- `anatovector.svg`: left panel is the trace, right panel is the F13 illustration
- `trace.svg`: trace only, in the original coordinate frame (can overlay the original)
- `f13.svg`: raw F13 response
- `provenance.json`: what each layer is and how it was made

---

## 4. Step 2: Making the synthetic pneumonia (`synth.py`)

**Why synthetic:** a fair "before/after" needs the *same chest* with only the disease changed. Starting from one real film and adding a known opacity gives that pair, plus a **ground-truth mask**, so we can test whether the comparison finds the change.

**What pneumonia looks like on X-ray:** air (dark) in part of the lung is replaced by fluid or pus, so that area turns white ("consolidation"). The classic textbook case is the right lower lobe.

**Algorithm:**
1. Segment the baseline lungs (§3.3). Pick one lung with `--side`. The default is `image-left`, which is the patient's right on a standard frontal film.
2. Pick a vertical zone with `--zone`: `upper` (0–40% of lung height), `middle` (30–70%) or `lower` (55–100%, the default).
3. Build an opacity field `0..1`:
   - **band**: two sigmoids, so it rises at the top of the zone and fades smoothly
   - × **patchiness**: multi-scale smooth random noise (cells of 160/70/30 px); `--seed` makes it repeatable
   - × **feathered lung mask**: the mask blurred by ~2.5% of image size, so it stays inside the lung with soft edges
4. Brighten towards soft-tissue density:
   `new = old + severity × field × (225 − old)`. `--severity` sets the strength (default 0.7).
5. Add slight film grain, burn **"SYNTHETIC – NOT A PATIENT IMAGE"** into the pixels, and save:
   - `synthetic_pneumonia_<side>_<zone>.png`: the image
   - `…_groundtruth.png`: where we changed it (> 12 grey levels)
   - `….json`: sidecar with `synthetic: true` and all parameters

Example variants:
```sh
uv run python -m anatovector.synth samples/chest_xray_pa.png --side image-right --zone middle --severity 0.5 --seed 7
```

---

## 5. Step 3: Comparing two X-rays (`compare.py`)

### 5.1 Registration: put both images in the same coordinates
Two X-rays are never taken in exactly the same position. Before comparing, the follow-up is **warped onto the baseline**:
- Method: OpenCV **ECC** (enhanced correlation coefficient), **affine** model (shift, rotate, scale, shear), fitted on 512 px blurred copies.
- The fit **ignores the lungs** and uses bones, mediastinum and soft tissue only. Otherwise a new opacity would drag the alignment towards itself.
- Output: `registration.correlation` (1.0 = identical) and the affine matrix in `metrics.json`.
- After this step **everything is in baseline pixel coordinates**, so paths from the two films can be compared directly.

Demo result: correlation 0.98, residual shift about 6 px (≈ 0.3% of image height).

### 5.2 Vectorize both
The tone trace and lung outlines are made for the baseline and for the *registered* follow-up, using the same code as §3.

### 5.3 Brightness normalization
Exposure differs between films. We fit a linear map `follow → gain·follow + offset` so the follow-up's 5th/95th brightness percentiles match the baseline's, **using only pixels outside the lungs**. The lungs are where disease changes things, so they're kept out of the reference. Recorded in `brightness_normalization`.

### 5.4 The difference ("what got whiter")
1. `delta = smooth(follow_normalized − baseline)` on the working grid (Gaussian σ = 3 px).
2. **Opacity regions** = `delta > threshold` (default **+15 grey levels**, `--threshold`) **inside the baseline lungs**. Morphological opening removes speckle, and regions under 0.5% of the lung area are dropped.
3. Each region → contour → **SVG path** (`opacity-1`, `opacity-2`, …), largest first.
4. **Iso-delta contours**: the same at +15 / +30 / +45 drawn as three stacked translucent red paths. This is a vector "heat map" of *how much* whiter.

### 5.5 Measurements (attributes)
All geometry is computed **from the vector paths** in `measure.py`:

| Function | Formula |
|---|---|
| `shoelace_area` | ½·\|Σ(xᵢ·yᵢ₊₁ − xᵢ₊₁·yᵢ)\| (Gauss shoelace formula) |
| `centroid` | area-weighted polygon centroid |
| `perimeter` | sum of edge lengths |
| `bbox` | min/max of the points |
| `iou(a, b)` | \|a∩b\| / \|a∪b\| after rasterizing both paths |
| `mean_boundary_distance` | average distance between the two outlines, both directions, via distance transform |

**Per lung** (`metrics.json → lungs[]`):

| Attribute | Meaning | How to read it |
|---|---|---|
| `baseline.vector.area_px` / `followup.vector.area_px` | area of the aerated lung outline | Smaller after = less air-filled lung visible |
| `change.aerated_area_change_pct` | (after − before) / before | Demo: right −41.8%, left −0.4% |
| `aerated_fraction_pct` | share of the *baseline* lung area darker than the air threshold (Otsu) | "how much of the lung looks air-filled" |
| `mean_grey` | average brightness inside the baseline lung (0–255) | higher = whiter |
| `change.outline_iou` | overlap of before/after outlines | 1 = unchanged shape. Demo: right 0.57, left 0.99 |
| `change.outline_mean_shift_px` | how far the outline moved on average | |

**Per opacity region** (`metrics.json → opacity_regions[]`):

| Attribute | Meaning |
|---|---|
| `vector.area_px`, `centroid_x/y`, `bbox_*` | geometry of the region path |
| `lung`, `patient_side`, `image_side` | which lung it overlaps most |
| `zone` | upper / middle / lower third of that lung, by centroid height |
| `pct_of_lung_area` | region area / baseline lung area |
| `mean_grey_before → after`, `mean_grey_delta`, `max_grey_delta` | how much whiter |
| `area_mm2` | only when DICOM pixel spacing is present; otherwise `null` |

**Validation:** if the follow-up has a synthetic sidecar JSON, the detected regions are compared with the ground-truth mask. Demo: **Dice 0.96**, meaning the pipeline found almost exactly the area we inserted.

### 5.6 F13 explainer
The prompt is **built from the measurements**, e.g.
`labelled diagram of the human lungs, front view, with pneumonia shown as a shaded area in the lower part of the right lung`.
The result is panel 4 and `f13_explainer.svg`, labelled *illustrative*. It is sanitized (no scripts, event handlers or external links) and its IDs are prefixed before embedding.

Known limitation: F13 often ignores the "shaded area" and "labelled" parts and draws healthy lungs. Treat panel 4 as a general anatomy picture. Try other wording with a different prompt, for example "the human lungs, labelled", plus a separate highlight.

### 5.7 Outputs (`output/compare-<base>-vs-<follow>-<time>/`)

| File | For whom | Content |
|---|---|---|
| `compare.svg` | patient / clinician | 4 panels (before · after · what changed · F13), plain-language summary, table; **all values in `data-*` attributes and a `<metadata>` JSON block** |
| `diff_overlay.svg` | developers / overlay on the original | only the change layers, baseline coordinates, transparent background |
| `baseline_trace.svg`, `followup_trace.svg` | developers | each vectorized film with its lung outline |
| `f13_explainer.svg` | — | raw F13 drawing |
| `metrics.json` | machines | every number above |
| `report.md` | humans | summary, tables, validation |

**How to read panel 3 ("What changed"):**
- **Red** (three intensities): got whiter, deeper red = more.
- **Yellow outline + number**: a measured opacity region.
- **Blue dashed**: lung outline before. **Orange**: aerated lung outline now. The gap between them is lung that is no longer air-filled.

**Plain-language summary:** generated only from the measured values (zone, side, %), always ending with "your doctor explains what this means". It never names a diagnosis.

---

## 6. Step 4: Extracting values from the SVG (`extract.py`)

The SVG is **self-describing**. Every measured shape stores its values as attributes:

```xml
<path id="opacity-1" d="M…Z"
      data-patient-side="right" data-zone="lower"
      data-area-px="494148.6" data-pct-of-lung="53.9"
      data-grey-before="80.3" data-grey-after="138.8" data-grey-delta="58.3" …/>
<path id="followup-lung-image-left" d="M…Z" data-phase="followup"
      data-area-px="533935.5" data-aerated-pct="57.5" …/>
```

`extract` reads those attributes, **recomputes the geometry from `d`**, and checks they agree (`area_check = ok`):

```
id                         phase     patient-side  zone   aerated-pct  area-px   geom_area_px  area_check  pct-of-lung ...
baseline-lung-image-left   baseline  right                97.7         916751.5  916751.5      ok
followup-lung-image-left   followup  right                57.5         533935.5  533935.5      ok
opacity-1                            right         lower               494148.6  494148.6      ok          53.9 ...
```

The same works in a browser, so a frontend needs no Python:
```js
const svg = new DOMParser().parseFromString(text, "image/svg+xml");
for (const p of svg.querySelectorAll("path[id^=opacity-]"))
  console.log(p.id, p.dataset.zone, p.dataset.patientSide, +p.dataset.areaPx);
const metrics = JSON.parse(svg.querySelector("metadata").textContent);
```

`--metadata` prints the embedded full `metrics.json`. `--csv FILE` writes the table.

---

## 7. Using real X-ray pairs

- Use two films of the **same person, same projection** (both PA or both AP). Registration handles shifts and small rotations, not different projections.
- DICOM gives pixel spacing → areas also in mm². PNG/JPEG stays in px.
- Real pneumonia datasets for testing: RSNA Pneumonia Detection Challenge, the Kermany/Guangzhou pediatric set, NIH ChestX-ray14. Check their licences. They are mostly *different patients*, so for before/after demos keep using `synth.py` or a licensed longitudinal set.
- **Privacy:** only de-identified images. Never send image data to F13 or anywhere else (the code never does; only the text prompt goes to F13).

---

## 8. Known limitations (say these in the pitch)

1. **Lung segmentation is heuristic**: it works on clean adult PA films and can fail on low-contrast, rotated or pediatric images. Swap in a trained model for reliability.
2. **Synthetic pneumonia imitates appearance only**: no air bronchograms, effusion or volume loss.
3. **"Whiter" ≠ disease**: exposure, positioning, breathing depth and devices also change brightness. A clinician interprets.
4. **Pixels, not millimetres** unless DICOM spacing exists. A single frontal film can't give true 3D volume.
5. **Orientation** is assumed standard (image-left = patient right). Check the L/R marker.
6. **F13 is text-only**, so its illustration is not patient-specific and may not show the finding.

---

## 9. Changing things

| I want to… | Change |
|---|---|
| detect fainter changes | `compare --threshold 10` |
| smoother / more detailed tone trace | `--levels` in the single run, or `trace_tones(levels=…)` |
| a different finding in the synthetic image | `synth --side/--zone/--severity/--seed` |
| better lungs | replace `segment_lungs()` in `xray.py` (must return `Layer`, mask) |
| other language for the F13 drawing | `--language de` |
| the patient sentences | `plain_summary()` in `compare.py` |
