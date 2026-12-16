# SAM2 Interactive Annotation

[![CI](https://github.com/abdoei/sam/actions/workflows/ci.yml/badge.svg)](https://github.com/abdoei/sam/actions/workflows/ci.yml)

Local web app for interactive image annotation and short-video mask propagation with
[SAM 2](https://github.com/facebookresearch/sam2). The project compares SAM2
prompting against a manual-outline baseline on a fixed COCO subset, recording mask
quality (IoU/Dice) and annotation time.

- **Backend:** Python 3.11/3.12, FastAPI, Pillow/NumPy, pycocotools
- **Frontend:** React 19, TypeScript, Vite
- **Inference:** runs locally on your machine (`cpu` or `mps`); images, frames, and
  prompts are sent only to the local backend, not to a hosted segmentation service

## Project status

The codebase covers all three course milestones:

- **M1 - proposal & inference demo:** reproducible stack, COCO subset download, and
  prompted SAM2 image inference in the browser.
- **M2 - working annotation tool:** multi-object prompting, saved annotations,
  per-object annotation timing, and IoU/Dice scoring against COCO ground truth.
- **M3 - evaluation & polish:** manual polygon/freehand baseline, per-condition
  results pages, ZIP export, merged reports/charts, paired time-savings comparison,
  and a small video-tracking workflow.

Team ownership (from the proposal): Student A - COCO data preparation and manual
baseline; Student B - model/tooling plus evaluation/integration.

## What the app does

### Image annotation (COCO subset)

- Loads a fixed 291-image COCO 2017-val subset (from 300 selected IDs, 9 excluded;
  see [Data](#coco-data-layout)).
- Selecting a COCO image creates one tracked object per non-crowd ground-truth
  annotation, named within its category (`person #1`, `person #2`, …) so multiple
  instances are independently selectable.
- Ground-truth boundaries are never drawn on the canvas. Selecting an object row
  zooms to that object's bbox (with margin) and briefly flashes its cyan reference
  mask; **Fit image** restores the full view. **Show reference mask** toggles the
  COCO ground-truth mask under the prediction.
- Two annotation conditions, switchable from the toolbar (switching clears an
  in-progress outline so conditions cannot be mixed):
  - **SAM2 prompts** - positive/negative point and box prompts per object.
  - **Manual outline** - click polygon vertices or trace freehand; multi-part
    objects are supported via **Add another part** (union) / **Undo last part**.
- Accepting a SAM2 mask or scoring an outline compares the prediction to the selected
  object's COCO ground-truth mask and records IoU, Dice, prompt/shape data, and
  elapsed annotation time.
- Timing semantics: the annotation timer starts on the first prompt/outline action.
  Reaching an acceptable SAM2 mask can take several generation trials; the stored
  cost is the **total model time across all trials** (`inference_seconds` /
  `inference_runs`) plus total annotation seconds.
- SAM2 and polygon results are stored separately (`data/evaluation/` vs
  `data/evaluation_polygon/`) and can never be mixed. The UI restores per-object
  completion/IoU from saved results when an image is reopened.
- Local image upload is also supported (same prompt tools and timing), but COCO
  scoring/export is only available for bundled subset images.

### Video tracking (local MP4)

- Accepts local MP4 files up to 100 MiB. For videos longer than 15 s, pick a 15 s
  segment with the slider and apply it.
- The browser samples up to 30 frames at 2 fps (max 1280 px long edge / 921,600 px),
  then the backend propagates prompts with the SAM2 video predictor.
- Supports up to 20 tracked objects; each object keeps its own per-frame point/box
  prompts and tracked mask sequence. Prompts can be edited before tracking.
- Sampled-frame mask PNGs can be downloaded. Video masks are **not** COCO-scored and
  the workflow exports masks (not an overlay movie). Frames/prompts stay local.

### Results, export, and reporting

- **Results** page shows run totals (finished images, annotation count, mean IoU/Dice,
  mean time) per condition, grouped by image; filter by condition/category/image id,
  sort by IoU/time/category; click a row to overlay the saved mask on the source image.
- **Export (.zip)** bundles `predictions.json` (COCO RLE segmentation),
  `metrics.csv`, binary mask PNGs, and `manifest.json` (self-contained; records whose
  image is no longer in the subset are skipped and listed, not exported as dangling
  references).
- `scripts.compare_methods` writes a paired SAM2-vs-manual comparison
  (`data/comparison.json`) restricted to annotations covered by both conditions.
- `scripts.report` merges evaluation dirs / ZIP exports / CSVs and writes charts plus
  `summary.md`/`summary.json`/`results.csv` (paired comparison only when both
  conditions cover the same annotations; conflicting duplicate records are an error).

## Repository layout

```text
.
├── README.md
├── .github/workflows/ci.yml      # backend + frontend CI
├── backend/
│   ├── pyproject.toml            # uv project (Python 3.11/3.12)
│   ├── uv.lock
│   ├── app/                      # FastAPI app + domain logic
│   │   ├── main.py               # /api routes
│   │   ├── segmentation.py       # SAM2 image/video predictor integration
│   │   ├── prompts.py            # prompt validation/payloads
│   │   ├── polygon.py            # polygon/freehand validation + rasterization
│   │   ├── video.py              # sampled-frame video tracking
│   │   ├── coco.py               # subset lookup + evaluation record storage
│   │   └── metrics.py            # IoU/Dice
│   ├── scripts/                  # data prep, evaluation, export, reporting
│   └── tests/                    # pytest suite
├── frontend/
│   ├── package.json              # pnpm scripts
│   ├── vite.config.ts            # Vite + Vitest config (/api proxy)
│   ├── src/
│   │   ├── App.tsx               # app state/orchestration
│   │   ├── components/           # annotate/results/about UI
│   │   ├── hooks/                # feature hooks (canvas, prompts, media, video…)
│   │   ├── context/              # sliced annotate context (toolbar/stage/sidebar)
│   │   ├── services/             # typed API client + video frame sampling
│   │   ├── utils/                # pure helpers
│   │   ├── ResultsPage.tsx       # results table/export UI
│   │   └── SavedMaskPreview.tsx  # mask-over-image preview
│   └── test/                     # node:test (.mjs) + Vitest UI/hook tests
├── data/                         # local-only datasets/checkpoints/eval (gitignored)
└── docs/                         # proposal/report sources, selected image IDs, figures
```

## Requirements

- Python **3.11 or 3.12** with [uv](https://docs.astral.sh/uv/)
- Node.js **22.19+** and [pnpm](https://pnpm.io/) (CI runs Node 22/24)
- A SAM 2.1 Hiera-Tiny checkpoint + matching config (downloaded separately; weights
  are not stored in Git)

## Run locally

### 1) Backend

```sh
cd backend
uv sync --group dev                 # add --extra sam2 to install SAM2
uv run uvicorn app.main:app --reload
```

The API listens on `http://127.0.0.1:8000` (also exposed under `/api/...` for the
Vite proxy).

### 2) Frontend

```sh
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

Open the URL printed by Vite. The dev server proxies `/api` to
`http://127.0.0.1:8000`.

> If Vite fails with `Cannot find package 'vitest' imported from .../vite.config.ts`,
> your frontend dependencies are out of date - run `pnpm install` in `frontend/`.

### 3) Enable SAM2 inference

Download the official SAM 2.1 Hiera-Tiny checkpoint and point the backend at it (see
[`data/README.md`](data/README.md) for the verified checksum):

```sh
cd backend
uv sync --extra sam2 --group dev
export SAM2_CONFIG=configs/sam2.1/sam2.1_hiera_t.yaml
export SAM2_CHECKPOINT="$PWD/../data/checkpoints/sam2.1_hiera_tiny.pt"
export SAM2_DEVICE=cpu   # or mps
uv run uvicorn app.main:app --reload
```

Notes:
- The default targets **SAM2.1 Hiera-Tiny**; do not pair a checkpoint with a different
  model config.
- Until a matching checkpoint is configured, `/api/health` reports the model as not
  ready and segmentation endpoints return an explicit error (no placeholder masks).
- Upload limits: image/annotation payloads 15 MiB and 25M pixels; sampled video frames
  2 MiB each, max 30 frames, max 1280 px / 921,600 px per frame, MP4 upload 100 MiB.

## COCO data layout

All dataset/model artifacts under `data/` are local-only and gitignored (see
[`data/README.md`](data/README.md)).

```sh
cd backend
uv run python -m scripts.download_coco_subset   # official COCO val2017 annotations + selected JPEGs
uv run python -m scripts.export_gt_masks        # non-crowd GT masks for scoring
```

Details:
- Selects 300 images from COCO 2017 val, seed `42`, 1-8 non-crowd instances/image;
  downloads only the selected JPEGs (not the full val2017 archive). Resumable.
- 9 originally selected IDs were removed (leaving **291 images / 934 annotations**):
  `44877, 61960, 110784, 261535, 281754, 301867, 327601, 377239, 463618`. They are
  blocked by `EXCLUDED_IMAGE_IDS` so reruns cannot reintroduce them.
- Selected IDs are recorded in [`docs/selected_image_ids.json`](docs/selected_image_ids.json).
- Ground-truth masks go to `data/gt_masks/`. Review source image licenses before
  redistribution; do not commit COCO images or derived masks.

Inspect the subset / reuse an existing local COCO layout:

```sh
uv run python -m scripts.inspect_coco data/coco_subset/annotations/subset.json
uv run python -m scripts.inspect_coco
uv run python -m scripts.prepare_coco_subset
```

## Using the web app

1. **Annotate tab** - pick *Image* or *Video*.
2. **Image:** choose a COCO sample (dropdown or *Jump to id*) or upload a local image.
   Select a tracked object row, then add SAM2 prompts or draw a manual outline.
   Generate/score, then *Accept annotation* to persist the SAM2 result.
3. **Reference mask:** toggle to compare against the COCO GT mask (cyan). Use
   *Fit image* to exit bbox zoom.
4. **Video:** upload an MP4, set the 15 s segment if needed, add per-object prompts on
   sampled frames, *Track objects through video*, then download mask frames.
5. **Results tab:** review/filter/sort saved results, preview a mask overlay, and export
   a ZIP.

For the graded M2 set and its per-annotator split, see
[`docs/m2-annotation-set.md`](docs/m2-annotation-set.md).

## API (local)

Core endpoints (all under `/api`, most also available without the prefix where noted):

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` (`/health`) | service + model status |
| GET | `/v1/models` | OpenAI-style model list (SAM2 when ready) |
| GET | `/api/coco/images` | COCO subset image/annotation index |
| GET | `/api/coco/images/{image_id}` | serve a subset JPEG |
| GET | `/api/coco/images/{image_id}/masks/{annotation_id}` | GT mask PNG (for reference overlay) |
| POST | `/api/segment` | SAM2 mask for an uploaded image + prompts |
| POST | `/api/video/track` | propagate per-object prompts across sampled frames |
| POST | `/api/annotations` | score + save a SAM2 mask (COCO image) |
| POST | `/api/annotations/polygon` | score + save a manual polygon/freehand outline |
| GET | `/api/results?image_id=` | saved results + per-scope/all summaries |
| GET | `/api/results/masks/{image_id}/{annotation_id}.png?method=` | saved prediction mask |
| GET | `/api/export?methods=sam2,polygon` | download a ZIP export |

## Evaluation & reporting commands

Run from `backend/` (evaluation data is read from `../data/...`):

```sh
# Compare SAM2 vs manual outline (writes data/comparison.json)
uv run python -m scripts.compare_methods

# Export annotations
uv run python -m scripts.export_annotations
uv run python -m scripts.export_annotations --method sam2
uv run python -m scripts.export_annotations --out dist --stem run1

# Merge sources and generate charts + summary (writes data/reports/)
uv run python -m scripts.report
uv run python -m scripts.report ~/mate-run.zip
uv run python -m scripts.report data/evaluation ~/mate-run.zip --out dist/report

# Offline mask evaluation from a CSV manifest
uv run python -m scripts.evaluate_masks
```

## Testing & CI

| Backend pipeline | Frontend pipeline |
| --- | --- |
| [![Backend CI](https://img.shields.io/github/actions/workflow/status/abdoei/sam/ci.yml?branch=main&label=backend)](https://github.com/abdoei/sam/actions/workflows/ci.yml) | [![Frontend CI](https://img.shields.io/github/actions/workflow/status/abdoei/sam/ci.yml?branch=main&label=frontend)](https://github.com/abdoei/sam/actions/workflows/ci.yml) |
| Python 3.11 / 3.12 | Node.js 22 / 24 |
| Ruff + pytest | Oxlint + Node tests + Vitest + build |

Run the backend checks from `backend/`:

```sh
uv run ruff check .
uv run pytest
```

Run the frontend checks from `frontend/`:

```sh
pnpm lint          # oxlint
pnpm test          # node:test (pure logic) + vitest run (UI/hooks)
pnpm test:unit     # node:test only
pnpm test:ui       # vitest/jsdom only
pnpm build         # tsc -b + vite build
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on push/PR:
Ruff + pytest on Python 3.11/3.12, and `pnpm lint` + `pnpm test` +
`pnpm build` on Node 22/24.

## Reproducibility notes

- Subset selection is deterministic (seed 42, explicit filters, recorded IDs). Keep
  `docs/selected_image_ids.json`, annotation split, lockfiles, model config, and
  checkpoint identity with any reported result.
- Do not report placeholder or unmeasured timing/quality values.
- Conflicting duplicate records (same annotation+method, different measurements) are
  treated as errors during merge/reporting; identical duplicates collapse.
- `data/` artifacts (images, masks, checkpoints, evaluation outputs) are gitignored on
  purpose.

## References & acknowledgments

- SAM 2: [facebookresearch/sam2](https://github.com/facebookresearch/sam2) (Meta) -
  model/checkpoint subject to SAM 2 license/terms; review before use/redistribution.
- COCO: [cocodataset.org](https://cocodataset.org/) - images/annotations subject to
  their original licenses.
- The COCO subset/mask-export workflow follows the public layout shared by
  [Almaz-Elbery/dip-sam2-annotation](https://github.com/Almaz-Elbery/dip-sam2-annotation);
  scripts here are independently adapted for this project.

## Report / disclosure

Report sources live in [`docs/`](docs/) (`m1_proposal.tex`, `m2_progress.tex`,
`m3_final.tex`). Per course instructions, the report discloses AI-assisted code
scaffolding; all measurements and claims must be verified by the team.
