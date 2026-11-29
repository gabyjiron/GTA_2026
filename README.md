# AnatoVector: chest X-ray in, measurable SVG out

AnatoVector turns a chest X-ray into a **layered vector image (SVG)**. It traces the film and outlines the lungs. Given two films of the same person, it shows **what changed** between them. Every measured shape carries its numbers inside the SVG, so the file explains itself without the original pixels or this code.

An educational illustration from the **F13 Espresso API** sits next to the trace. F13 only ever receives a short text prompt, never the image.

> **Not a medical device.** This is an educational prototype built at Big Berlin Hack 2026. All values are image measurements in pixels, not clinical measurements. A clinician interprets X-rays. Use de-identified images only.

---

## How it works

```mermaid
flowchart LR
  A[Baseline X-ray] --> V1[Vectorize<br/>tones + lungs]
  B[Follow-up X-ray] --> R[Register onto<br/>baseline] --> N[Match<br/>brightness] --> V2[Vectorize]
  V1 --> D[Diff inside lungs:<br/>what got whiter?]
  V2 --> D
  D --> M[Measure the<br/>vector paths]
  M --> S[compare.svg<br/>values in data-* attributes]
  M --> J[metrics.json + report.md]
  M -->|text prompt only| F[F13 Espresso API] --> S
```

### 1. Vectorize one X-ray (runs locally)
- **Load** PNG/JPEG/TIFF/DICOM as grayscale. DICOM is decoded locally and only technical metadata is kept (no names, IDs or dates).
- **Tone trace:** the image is cut into brightness bands (default 6). Each band becomes one SVG path, so the X-ray itself is redrawn as vectors.
- **Lung outlines:** classical computer vision, not AI. Otsu threshold → drop dark areas touching the border (air outside the body) → keep the two largest dark blobs → smooth. This finds the **air-filled** lung. Lung filled with fluid turns white and falls outside the outline.
- All paths are in the **original image's pixel coordinates**, so they overlay the film exactly.

### 2. Compare two X-rays of the same person
1. **Register:** warp the follow-up onto the baseline (affine ECC alignment, fitted on bones and soft tissue, ignoring the lungs).
2. **Normalize brightness:** match exposure using tissue **outside** the lungs.
3. **Diff:** find areas inside the lungs that got **whiter** by more than 15 grey levels (`--threshold`). On an X-ray, air is dark and fluid or tissue is white, so pneumonia shows up as a whiter area.
4. **Measure:** each changed area becomes an SVG path. Its area, centroid, lung side and zone (upper / middle / lower) are computed from the path geometry and stored as `data-*` attributes.
5. **Explain:** a plain-language summary built only from the measured values, plus an F13 drawing whose prompt is written from the findings (e.g. "…shaded area in the lower part of the right lung").

### 3. Read the values back
`anatovector.extract` reads the `data-*` attributes from any output SVG, recomputes the geometry from the paths and checks they agree. A browser can do the same with `DOMParser`, with no Python needed.

### Why F13 never sees the image
The Espresso API is text in, SVG out, and rejects image input. So everything tied to the patient is computed locally and is exact to the source pixels. F13 adds an *illustration*, kept in its own panel and never overlaid on the patient's anatomy.

Full step-by-step explanation of every algorithm, formula and output: **[docs/PIPELINE.md](docs/PIPELINE.md)**.

---

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/) (`brew install uv`).

```sh
uv sync                     # install dependencies into .venv/
cp .env.example .env        # then set ESPRESSO_API_KEY (keys expire after 48 h), GEMINI_API_KEY and GRADIUM_API_KEY
```

`.env` is gitignored; keys are never printed or written to any output.

No key? Add `--no-f13` to any command and everything else still works offline.

### Run on your own images

1. Put your images in `input/` (see [input/README.md](input/README.md)):
   ```
   input/single/my_xray.png                 → one run per image
   input/pairs/<name>/baseline.png          → one comparison per folder
   input/pairs/<name>/followup.png
   ```
2. Run everything:
   ```sh
   uv run python -m anatovector.run
   ```
3. Open the SVGs in `output/` in a browser. Hover a shape to see its values.

To try it with the bundled samples first:

```sh
mkdir -p input/pairs/example-pair
cp samples/chest_xray_pa.png input/single/
cp samples/chest_xray_pa.png input/pairs/example-pair/baseline.png
cp samples/synthetic_pneumonia_image-left_lower.png input/pairs/example-pair/followup.png
cp samples/synthetic_pneumonia_image-left_lower.json input/pairs/example-pair/followup.json
cp samples/synthetic_pneumonia_image-left_lower_groundtruth.png input/pairs/example-pair/
uv run python -m anatovector.run
```

### Individual commands

| Command | What it does |
|---|---|
| `uv run python -m anatovector.run` | Process everything in `input/` |
| `uv run python -m anatovector IMAGE` | One X-ray → layered SVG (trace + F13 illustration) |
| `uv run python -m anatovector.compare BASELINE FOLLOWUP` | Before/after comparison |
| `uv run python -m anatovector.synth IMAGE` | Make a **synthetic** pneumonia version of a normal film (for testing, with a ground-truth mask) |
| `uv run python -m anatovector.summarize [FOLDER] --show-prompts` | Lay + clinician text summaries of a comparison (Gemini), printing exactly what is sent |
| `uv run python -m anatovector.extract output/compare-*/compare.svg --csv values.csv` | Read the values back out of an SVG |
| `uv run python -m anatovector.voice [FOLDER] --language de` | Read the lay summary aloud (Gradium) |

Useful options: `--no-f13`, `--no-summary`, `--no-voice`, `--language de`, `--threshold 10` (compare), `--levels 8` (single run), `--embed-original` (single run). Run any command with `--help` for details.

---

## Outputs

**Single image** → `output/<image>-<time>/`

| File | Content |
|---|---|
| `anatovector.svg` | Trace panel + F13 illustration panel |
| `trace.svg` | Trace only, original pixel coordinates (overlays the film) |
| `f13.svg` | Raw F13 drawing |
| `f13.png` | F13 photo-style picture (when F13 returns one) |
| `provenance.json` | What each layer is, how it was made, what was sent to F13 |

**Comparison** → `output/compare-<baseline>-vs-<followup>-<time>/`

| File | Content |
|---|---|
| `compare.svg` | 4 panels (before · after · what changed · F13), summary and table. All values in `data-*` attributes and a `<metadata>` JSON block |
| `diff_overlay.svg` | Change layers only, transparent, baseline coordinates |
| `baseline_trace.svg`, `followup_trace.svg` | Each vectorized film with its lung outline |
| `metrics.json` | Every number: registration, per-lung and per-region measurements, validation |
| `report.md` | Plain-language report |
| `summary_lay.md` | Gemini summary for a patient or family member (prompt: `anatovector/prompts/lay.md`) |
| `summary_clinician.md` | Gemini technical summary for a clinician (prompt: `anatovector/prompts/clinician.md`) |
| `llm_log.json` | Every Gemini call: model, full prompt, the FACTS JSON sent, raw response, tokens. Only measured numbers are sent: no image, pixels or file names |
| `summary_lay.wav` | The lay summary read aloud by **Gradium** (only the summary text is sent) |
| `voice_log.json` | Voice used and the exact text sent to Gradium |

In the "what changed" panel: **red** = got whiter (deeper red = more), **yellow** = a measured region, **blue dashed** = lung outline before, **orange** = air-filled lung outline now.

---

## Repository layout

```
anatovector-lungs/
├── README.md               you are here
├── pyproject.toml          dependencies (managed with uv)
├── uv.lock
├── .env.example            copy to .env and add your API keys
├── anatovector/            the pipeline (Python package)
│   ├── run.py              batch runner over input/
│   ├── __main__.py         single-image CLI
│   ├── compare.py          before/after comparison CLI
│   ├── synth.py            synthetic pneumonia generator
│   ├── extract.py          read values back from an SVG
│   ├── xray.py             loading, tone trace, lung segmentation
│   ├── measure.py          geometry on SVG paths (area, centroid, IoU, …)
│   ├── compose.py          SVG layout and F13 sanitizing
│   ├── f13.py              F13 Espresso API client
│   └── voice.py            Gradium text-to-speech of the lay summary
├── input/                  ← your images go here (gitignored)
│   ├── single/
│   └── pairs/
├── samples/                public sample film + synthetic pneumonia pair
├── output/                 results (gitignored)
└── docs/
    └── PIPELINE.md         in-depth explanation of every step
```

---

## Validation and limitations

- **Synthetic test:** on the sample pair, the detected change matches the inserted synthetic pneumonia with **Dice 0.96**.
- **Lung segmentation is heuristic.** It works on clean adult frontal (PA) films and can fail on low-contrast, rotated or pediatric images. `segment_lungs()` in `xray.py` can be swapped for a trained model without changing anything else.
- **"Whiter" is not a diagnosis.** Exposure, positioning, breathing depth and devices also change brightness.
- **Pixels, not millimetres,** unless DICOM pixel spacing is present.
- **Orientation** is assumed standard (image-left = patient's right).
- **F13 drawings are illustrative.** They are not patient-specific and may not show the finding.

---

## Credits

- Sample image `samples/chest_xray_pa.png`: Wikimedia Commons, "Chest Xray PA 3-8-2010.png", public domain (CC0).
- `samples/synthetic_pneumonia_*`: generated from that image by `anatovector.synth`. **Synthetic, not a patient image.**
- Illustrations: F13 Espresso API.
- Summaries: Google Gemini. Voice: Gradium.
