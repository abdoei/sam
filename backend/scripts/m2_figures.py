"""Figures for the milestone-2 report that the generic report cannot draw.

Three things the numbers need pictures for:

* where the masks disagree with the ground truth (a row per case: truth, SAM 2,
  manual outline, with the truth drawn over each prediction),
* how often a method returns an object as several disjoint regions, and what that
  costs in IoU,
* which categories separate the two methods, restricted to the categories with
  more than one annotated object.

Colours match ``scripts/report.py`` so figures from both scripts sit together.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SAM2_COLOUR = "#2563eb"
OUTLINE_COLOUR = "#d97706"
TRUTH_COLOUR = "#dc2626"

# One case per failure mode the report discusses, plus a case where both methods
# agree with each other and disagree with COCO.
QUALITATIVE_CASES = [
    (436370, "person", "works: one prompt set, clean boundary"),
    (573455, "bench", "fragments: slats returned as separate regions"),
    (1533127, "bowl", "over-covers: object fills most of the frame"),
    (1681121, "person", "truth is the outlier: both methods agree, COCO does not"),
]


def _mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 0


def _contour(mask: np.ndarray) -> np.ndarray:
    """Pixels with a background neighbour, drawn as the outline of a mask."""
    padded = np.pad(mask, 1, constant_values=False)
    neighbours = (
        padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    )
    return mask & ~neighbours


def fragmentation_figure(rows: list[dict], out_dir: Path, written: list[Path]) -> None:
    def bucket(count: int) -> str:
        if count == 1:
            return "1 region"
        if count == 2:
            return "2 regions"
        if count <= 5:
            return "3-5 regions"
        return "6+ regions"

    labels = ["1 region", "2 regions", "3-5 regions", "6+ regions"]
    series = {
        "ground truth": [0] * 4,
        "SAM 2": [0] * 4,
        "manual outline": [0] * 4,
    }
    for row in rows:
        series["ground truth"][labels.index(bucket(int(row["parts_gt"])))] += 1
        series["SAM 2"][labels.index(bucket(int(row["parts_sam2"])))] += 1
        series["manual outline"][labels.index(bucket(int(row["parts_outline"])))] += 1

    fragmented = [r for r in rows if int(r["parts_sam2"]) > int(r["parts_gt"])]
    whole = [r for r in rows if int(r["parts_sam2"]) <= int(r["parts_gt"])]

    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    positions = np.arange(len(labels))
    width = 0.26
    for offset, (name, counts) in enumerate(series.items()):
        colour = {
            "ground truth": "#9ca3af",
            "SAM 2": SAM2_COLOUR,
            "manual outline": OUTLINE_COLOUR,
        }[name]
        left.bar(
            positions + (offset - 1) * width,
            counts,
            width=width,
            label=name,
            color=colour,
            alpha=0.9,
        )
    left.set_xticks(positions)
    left.set_xticklabels(labels, fontsize=8)
    left.set_ylabel("objects", fontsize=8)
    left.set_title("Disjoint regions per mask", fontsize=9, loc="left")
    left.legend(frameon=False, fontsize=7)
    left.grid(axis="y", alpha=0.25)

    means = [
        float(np.mean([float(r["iou_sam2"]) for r in fragmented])),
        float(np.mean([float(r["iou_sam2"]) for r in whole])),
    ]
    counts = [len(fragmented), len(whole)]
    bars = right.bar(
        ["fragmented\n(SAM 2 > truth)", "single region"],
        means,
        color=[SAM2_COLOUR, "#93b4f4"],
        width=0.55,
    )
    for bar, mean, count in zip(bars, means, counts):
        right.text(
            bar.get_x() + bar.get_width() / 2,
            mean + 0.02,
            f"{mean:.3f}\nn={count}",
            ha="center",
            fontsize=7,
        )
    right.set_ylim(0, 1.05)
    right.set_ylabel("mean IoU of SAM 2", fontsize=8)
    right.set_title("Cost of breaking an object up", fontsize=9, loc="left")
    right.grid(axis="y", alpha=0.25)
    for axis in (left, right):
        axis.tick_params(labelsize=8)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.tight_layout()
    for suffix in ("png", "svg"):
        path = out_dir / f"fragmentation.{suffix}"
        figure.savefig(path, dpi=200, bbox_inches="tight")
        written.append(path)
    plt.close(figure)


def category_figure(rows: list[dict], out_dir: Path, written: list[Path]) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
    entries = [
        (
            name,
            len(group),
            float(np.mean([float(r["iou_sam2"]) for r in group])),
            float(np.mean([float(r["iou_outline"]) for r in group])),
        )
        for name, group in grouped.items()
        if len(group) >= 2
    ]
    entries.sort(key=lambda item: item[3] - item[2])

    figure, axis = plt.subplots(figsize=(5.2, 0.32 * len(entries) + 1.0))
    positions = np.arange(len(entries))
    for position, (name, count, sam, outline) in zip(positions, entries):
        axis.plot([sam, outline], [position, position], color="#cbd5e1", zorder=1)
        axis.scatter([sam], [position], color=SAM2_COLOUR, s=26, zorder=2)
        axis.scatter([outline], [position], color=OUTLINE_COLOUR, s=26, zorder=2)
    axis.set_yticks(positions)
    axis.set_yticklabels(
        [f"{name} (n={count})" for name, count, _, _ in entries], fontsize=8
    )
    axis.set_xlim(0, 1.02)
    axis.set_xlabel("mean IoU against ground truth", fontsize=8)
    axis.set_title("Categories with more than one object", fontsize=9, loc="left")
    axis.scatter([], [], color=SAM2_COLOUR, s=26, label="SAM 2")
    axis.scatter([], [], color=OUTLINE_COLOUR, s=26, label="manual outline")
    axis.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.01, 0.45))
    axis.grid(axis="x", alpha=0.25)
    axis.tick_params(labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    for suffix in ("png", "svg"):
        path = out_dir / f"per_category_paired.{suffix}"
        figure.savefig(path, dpi=200, bbox_inches="tight")
        written.append(path)
    plt.close(figure)


def qualitative_figure(
    subset: dict,
    out_dir: Path,
    written: list[Path],
    cases: list[tuple[int, str, str]],
    name: str,
) -> None:
    images = {int(image["id"]): image for image in subset["images"]}
    categories = {int(c["id"]): str(c["name"]) for c in subset["categories"]}
    annotations = {int(a["id"]): a for a in subset["annotations"]}

    prepared = []
    for ann_id, _, note in cases:
        annotation = annotations[ann_id]
        image_id = int(annotation["image_id"])
        image_path = ROOT / "data/coco_subset/images" / images[image_id]["file_name"]
        full = np.asarray(Image.open(image_path).convert("RGB"))
        truth = _mask(ROOT / "data/gt_masks" / str(image_id) / f"{ann_id}.png")
        sam2 = _mask(ROOT / "data/evaluation/predictions" / f"{ann_id}.png")
        outline = _mask(ROOT / "data/evaluation_polygon/predictions" / f"{ann_id}.png")
        sam_record = ROOT / "data/evaluation/records" / f"{ann_id}.json"
        polygon_record = ROOT / "data/evaluation_polygon/records" / f"{ann_id}.json"
        iou_sam = float(json.loads(sam_record.read_text())["iou"])
        iou_outline = float(json.loads(polygon_record.read_text())["iou"])
        # Crop to the union of every mask, padded, or the object is a few pixels in
        # a full-frame photograph and the masks cannot be compared by eye.
        rows = np.flatnonzero(truth.any(axis=1))
        cols = np.flatnonzero(truth.any(axis=0))
        pad = int(0.25 * max(rows.max() - rows.min(), cols.max() - cols.min(), 8))
        top, bottom = max(0, rows.min() - pad), min(full.shape[0], rows.max() + pad + 1)
        left, right = max(0, cols.min() - pad), min(full.shape[1], cols.max() + pad + 1)
        crop = (slice(top, bottom), slice(left, right))
        prepared.append(
            {
                "ann_id": ann_id,
                "image_id": image_id,
                "note": note,
                "category": categories[int(annotation["category_id"])],
                "image": full[crop],
                "truth": truth[crop],
                "sam2": sam2[crop],
                "outline": outline[crop],
                "iou_sam": iou_sam,
                "iou_outline": iou_outline,
                "aspect": (bottom - top) / max(1, right - left),
            }
        )

    height_ratios = [max(0.6, min(1.5, case["aspect"])) for case in prepared]
    figure = plt.figure(figsize=(7.2, 2.3 * sum(height_ratios)))
    grid = figure.add_gridspec(
        len(prepared), 3, height_ratios=height_ratios, hspace=0.32, wspace=0.04
    )
    for row_index, case in enumerate(prepared):
        truth_outline = _contour(case["truth"])
        truth_title = f"ground truth · {case['category']} #{case['image_id']}"
        panels = [
            (case["truth"], truth_title, TRUTH_COLOUR, None),
            (case["sam2"], "SAM 2", SAM2_COLOUR, case["iou_sam"]),
            (case["outline"], "manual outline", OUTLINE_COLOUR, case["iou_outline"]),
        ]
        for column, (mask, title, colour, score) in enumerate(panels):
            axis = figure.add_subplot(grid[row_index, column])
            axis.imshow(case["image"])
            overlay = np.zeros((*mask.shape, 4))
            overlay[..., :3] = matplotlib.colors.to_rgb(colour)
            overlay[..., 3] = mask * 0.35
            axis.imshow(overlay)
            if column > 0:
                # The truth stays visible on the predictions, so under- and
                # over-coverage can be read directly.
                edge = np.zeros((*case["truth"].shape, 4))
                edge[truth_outline] = matplotlib.colors.to_rgba(TRUTH_COLOUR, 0.9)
                axis.imshow(edge)
            label = title if score is None else f"{title} · IoU {score:.3f}"
            axis.set_title(label, fontsize=7.5, loc="left", pad=3)
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_xlabel(case["note"], fontsize=7, loc="left", labelpad=3, color="#52525b")
            for spine in axis.spines.values():
                spine.set_edgecolor("#d4d4d8")
    for suffix in ("png", "svg"):
        path = out_dir / f"{name}.{suffix}"
        figure.savefig(path, dpi=200, bbox_inches="tight")
        written.append(path)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", type=Path, default=ROOT / "data/reports/m2/objects.csv")
    parser.add_argument(
        "--subset", type=Path, default=ROOT / "data/coco_subset/annotations/subset.json"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data/reports/m2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = list(csv.DictReader(args.objects.open()))
    subset = json.loads(args.subset.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    fragmentation_figure(rows, args.out, written)
    category_figure(rows, args.out, written)
    # Two figures of two cases each: four cases in one column would be taller than
    # a page and the caption would be pushed into the margin.
    qualitative_figure(
        subset, args.out, written, QUALITATIVE_CASES[:2], "qualitative_success_fragment"
    )
    qualitative_figure(
        subset, args.out, written, QUALITATIVE_CASES[2:], "qualitative_cover_reference"
    )
    for path in written:
        print(path)


if __name__ == "__main__":
    main()