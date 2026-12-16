# SAM2 Interactive Annotation

[![CI](https://github.com/abdoei/sam/actions/workflows/ci.yml/badge.svg)](https://github.com/abdoei/sam/actions/workflows/ci.yml)

A small, local web application for multi-object image/video annotation with SAM2
point and rectangle prompts.
The backend is Python/FastAPI and the frontend is React, TypeScript, and Vite. Model
inference runs locally; images and prompts are not sent to a hosted segmentation
service.

## Project stages

- **M1 — Proposal and inference demo:** set up the reproducible stack, inspect a
  COCO subset, and run prompted SAM2 inference in the browser.
- **M2 — Working annotation tool:** save annotations, measure per-image annotation
  time, and compare predicted masks with COCO ground truth using IoU.
- **M3 — Evaluation and polish:** complete the time-savings and IoU analysis, add
  usability improvements and a small user test, and package the demo/report.

The team has two members: Student A owns the COCO data preparation and manual
baseline; Student B combines the catalog's Student B (model/tool) and Student C
(evaluation/integration) responsibilities.

## Requirements

- Python 3.11 or 3.12 managed with [uv](https://docs.astral.sh/uv/)
- Node.js 20+ and [pnpm](https://pnpm.io/)
- The SAM2 checkpoint and matching configuration (downloaded separately; model
  weights are intentionally not stored in Git)

## Run locally

In one terminal:

```sh
cd backend
# uv sync --group dev
uv run uvicorn app.main:app --reload
```

In another terminal:

```sh
cd frontend
pnpm install
pnpm dev
```

Open the URL printed by Vite. The frontend proxies `/api` requests to
`http://127.0.0.1:8000`.

To install SAM2 in the Python environment, run `uv sync --extra sam2 --group dev`
from `backend`. After downloading the matching SAM2.1 Hiera-Tiny checkpoint, set
the model configuration and local checkpoint path before starting the backend:

```sh
export SAM2_CONFIG=configs/sam2.1/sam2.1_hiera_t.yaml
export SAM2_CHECKPOINT="$PWD/../data/checkpoints/sam2.1_hiera_tiny.pt"
export SAM2_DEVICE=cpu
```

The default configuration targets the small SAM2.1 Hiera-Tiny model; do not pair
a checkpoint with a different model configuration. Uploads are limited to 15 MiB
and 25 million pixels to keep local inference within reasonable memory bounds.

Until the checkpoint is installed and configured, the API reports that inference
is unavailable and returns an explicit error for segmentation requests; it does
not generate substitute masks.

## COCO data layout

The official-source, 300-image COCO download and checkpoint reproduction steps
are documented in [`data/README.md`](data/README.md). From `backend/`, run:

```sh
uv run python -m scripts.download_coco_subset
uv run python -m scripts.export_gt_masks
```

To inspect the downloaded subset:

```sh
uv run python -m scripts.inspect_coco data/coco_subset/annotations/subset.json
```

The subset downloader selects 300 images from COCO 2017 val using seed 42 and
1–8 non-crowd instances per image; it fetches only those JPEGs, not the full
val2017 image archive. Selected IDs that were later removed from the subset are
listed in `EXCLUDED_IMAGE_IDS` in `backend/scripts/prepare_coco_subset.py`, and
selection samples until it has the requested count from the remaining images, so
rerunning the downloader cannot reintroduce them. The selected IDs are recorded in
`docs/selected_image_ids.json`. All image, annotation, mask, and checkpoint
artifacts are ignored by Git. Read the source image licenses before redistribution.

In the web app, choose Image or Video mode. For images, select a COCO sample and
target object or upload a local image. Selecting a COCO sample loads one object
row per non-crowd ground-truth annotation, numbered within its category
(`person #1`, `person #2`, …), so several instances of the same category are
separately selectable and each is scored against its own annotation. Each row
carries a colour. Nothing is drawn over the image to mark the targets: selecting
a row zooms the view onto that annotation's bounding box with a generous margin
around it, so small objects become clickable without losing their surroundings,
and **Fit image** returns to the whole photograph. Selecting a row also flashes
that object's reference mask for two seconds, then returns the reference to off
(unless you had it switched on). **Show reference mask** overlays
the selected object's COCO ground-truth mask in cyan, under any SAM2 prediction, so
a mask can be compared with what it will be scored against; it is off by default
and resets when a new image is chosen. Ground-truth mask boundaries are never
drawn otherwise. After a mask is accepted, that row shows its IoU and untouched
rows stay blank. Uploaded images keep the free-form object flow, and add or
remove point and rectangle prompts for each object, then generate separate masks
in the object's display colour. Accepting a COCO annotation scores the selected
object's mask against the matching ground-truth mask and records IoU/Dice, prompt
data, and annotation time in ignored `data/evaluation/` files. Reaching an
acceptable mask usually takes several generation trials, so the result panel
reports the **total model time across all trials** for that object (with the trial
count and mean), and `inference_seconds` / `inference_runs` are stored in both the
record and `predictions.csv`. Uploaded images
can be segmented and timed, but COCO metrics are only available for the bundled
subset.

## Polygon baseline

The project compares SAM2 prompting against a manual outline baseline. A switch in
the canvas toolbar chooses the approach, so only the relevant tools are shown:

- **SAM2 prompts** — **Add object point**, **Add background point**, **Draw a box**.
- **Manual outline** — **Click vertices** or **Trace outline**.

Switching approach clears any outline in progress, so rings drawn for one condition
can never be scored as the other.

- **Click vertices** places a polygon vertex per click; click near the first vertex
  to close that part.
- **Trace outline** records an outline while dragging, simplified server-side to
  keep the stored shape faithful without storing every sample.

An object can be split into several visible pieces — a pill behind a television, a
person behind a pole. Each piece is a separate **part**: finish one with **Add
another part** and draw the next, and the prediction is the union of every part,
which is how COCO stores such instances. **Undo last part** removes the most
recent one, and **Score all parts** submits them together.

Both score against the selected object's COCO ground truth with the same IoU and
Dice comparison as SAM2, and use the same per-object timer (first press to
acceptance), so the two conditions are measured identically. The outline is
rasterised on the backend so neither condition can benefit from a different mask
conversion. Selecting a different object row clears any outline in progress,
because a zoom changes which image pixels a trace covered.

Results are kept apart: SAM2 writes to `data/evaluation/` and the polygon
condition to `data/evaluation_polygon/`, each with its own `predictions.csv`, so
the two can never be mixed. After annotating with both, compare them with:

```sh
uv run python -m scripts.compare_methods
```

It writes `data/comparison.json` with each condition's mean IoU/Dice and
annotation time, plus a paired comparison restricted to the annotations both
conditions covered, reporting the seconds saved and the percentage reduction.

## Exporting results

Results are also visible and exportable from the web app. The **Results** tab is a
full page rather than a panel, so the whole run can be reviewed:

- summary tiles for annotation count, mean IoU/Dice and mean time, plus a count
  per condition
- every annotation grouped by image, filterable by condition, category and image
  ID, and sortable by best IoU, slowest first, or category
- clicking a row overlays the saved mask on the source image, so it is clear what
  the mask actually captured; **Show mask only** toggles back to the stored PNG
- **Export (.zip)** downloads the same bundle the CLI produces

From the command line:

```sh
cd backend
uv run python -m scripts.export_annotations                    # every condition with results
uv run python -m scripts.export_annotations --method sam2      # one condition
uv run python -m scripts.export_annotations --out dist --stem run1
```

This writes `data/exports/<stem>-<method>.zip` (plus a `-comparison.json` when
several conditions are exported). Each archive is self-contained:

| File | Contents |
| --- | --- |
| `predictions.json` | COCO-format annotations; `segmentation` is compressed RLE, loadable with `pycocotools.COCO` |
| `metrics.csv` | Per-instance IoU, Dice and annotation time |
| `masks/<ann_id>.png` | Binary prediction masks, one per annotation |
| `manifest.json` | Counts, summary, tool versions and any skipped records |

Records whose image is no longer in the subset are skipped and listed in the
manifest's `skipped_records` rather than failing the export or being exported as a
reference to an image the recipient does not have.

## Merging results and generating charts

```sh
cd backend
uv run python -m scripts.report                              # live evaluation directories
uv run python -m scripts.report ~/mate-run.zip               # a teammate's export
uv run python -m scripts.report data/evaluation ~/mate-run.zip --out dist/report
```

Sources can be evaluation directories, exported `.zip` archives or metrics `.csv`
files, and any number can be merged. It writes to `data/reports/`:

| Output | Contents |
| --- | --- |
| `quality_distribution.png` / `.svg` | IoU and Dice box plots per condition |
| `time_distribution.png` / `.svg` | Annotation time box plots |
| `time_vs_quality.png` / `.svg` | Per-object time against IoU |
| `per_category.png` / `.svg` | Mean IoU per COCO category |
| `paired_comparison.png` / `.svg` | Mean IoU on annotations both conditions covered |
| `summary.md` / `summary.json` | Written findings, including the paired time saving |
| `results.csv` | Every merged record, one row each |

Pairs of records for the same annotation and condition that disagree are an error
rather than being averaged: identical measurements collapse (the same run exported
twice), but two different IoUs for one annotation means the sources are
incomparable and must be reported separately. The paired comparison is only
produced when both conditions annotated the same annotations.

Video mode accepts local MP4 files up to 100 MiB, including videos longer than
15 seconds. For long videos, choose a 15-second segment with the segment-start
slider and click **Apply tracking segment**. The browser samples up to 30 frames at 2
frames per second, scaling frames to at most 1280 pixels on the long edge and
921,600 pixels. Use the player and frame slider to add point or box prompts on
one or more sampled frames. Add a separate tracked object for each subject;
each object keeps its own point and rectangle prompts and mask sequence.
Prompts can be removed or corrected before choosing **Track objects through
video**. The app supports up to 20 objects. Each object's prompts are propagated independently in both
directions, so tracking time increases with the number of objects. Each object's
sampled-frame binary masks can be downloaded as PNGs. Video frames and prompts
are sent only to the local backend; video masks are not COCO scored, and the
video workflow currently exports masks rather than an overlay movie.

The inspection and local-copy scripts are still available for an already-downloaded
full COCO structure:

```sh
uv run python -m scripts.inspect_coco
uv run python -m scripts.prepare_coco_subset
```

For manually created masks, the standalone evaluator also accepts a CSV manifest
at `data/evaluation/predictions.csv`:

```csv
ann_id,prediction_path,elapsed_seconds
123456,123456-sam2-mask.png,18.42
```

`elapsed_seconds` is the interactive timer from the first prompt through accepting
the mask. Use the same start/stop definition for the manual-polygon baseline. Then,
from `backend/`, run:

```sh
uv run python -m scripts.evaluate_masks
```

The script writes per-instance IoU and Dice along with aggregate means and any
recorded annotation times. It rejects duplicate/unknown annotation IDs and
dimension mismatches rather than silently skipping samples.

## Reproducibility

The subset selection seed and filtering rules are explicit in the scripts. Keep
the selected image IDs, annotation split, software lockfiles, model configuration,
and checkpoint identity with any reported result. Do not report placeholder or
unmeasured timing/quality values. Commit `docs/selected_image_ids.json` after
generating the subset, but do not commit the COCO images or derived masks.

The COCO subset and mask-export workflow follows the public artifact layout shared
by the Student A project at
[Almaz-Elbery/dip-sam2-annotation](https://github.com/Almaz-Elbery/dip-sam2-annotation/tree/main/scripts);
the scripts in this repository are independently adapted for command-line use.

## Report

Use [`docs/m1_proposal.tex`](docs/m1_proposal.tex) as the report-writing template.
The report should disclose AI-assisted code scaffolding in line with the course
instructions, and all measurements and claims must be verified by the team.
