# input/: put your X-rays here

Everything in this folder except this README is **gitignored**, so your images are never pushed to GitHub. Use **de-identified** images only.

```
input/
├── single/                      one run per image
│   └── my_chest_xray.png
└── pairs/                       one before/after comparison per folder
    └── patient-a-march/
        ├── baseline.png         the earlier film
        └── followup.png         the later film (same person, same projection)
```

- **Formats:** PNG, JPEG, TIFF or DICOM (`.dcm`). DICOM also gives areas in mm².
- **Pairs:** the files must be named `baseline.<ext>` and `followup.<ext>`. The folder name becomes part of the output folder name.
- **Synthetic pairs** (optional): if the folder also has `followup.json` and the ground-truth mask it names (made by `anatovector.synth`), the comparison reports a Dice score against that mask. The example pair in the main README is set up this way.

Then run, from the repo root:

```sh
uv run python -m anatovector.run            # with F13 illustrations
uv run python -m anatovector.run --no-f13   # offline
```

Results go to `output/`.
