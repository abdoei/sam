"""Measure what the milestone-2 annotation session actually produced.

The report needs more than the mean IoU: whether the two methods agree with each
other, where they disagree with COCO, how quality falls with object size, and how
many disjoint parts an object has (the case where the model tends to fail).

Everything here is recomputed from the stored masks and records, so the numbers in
the report can be regenerated instead of trusted. Nothing here writes into the
evaluation directories.
"""

import argparse
import collections
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    if not union:
        return 0.0
    return float(np.count_nonzero(a & b)) / float(union)


def count_parts(mask: np.ndarray, min_pixels: int = 32) -> int:
    """Number of disjoint regions in a mask, ignoring specks.

    A mask with several disjoint regions is what the annotator called "multiple
    subobjects"; comparing this count between ground truth and each method shows
    whether a method merges parts, splits them, or drops them.
    """
    labels, runs = _label_runs(mask)
    sizes = collections.Counter(labels)
    # Label 0 is the background: counting it would make every mask at least one part.
    return sum(
        1 for label, size in sizes.items() if label != 0 and size >= min_pixels
    )


def _label_runs(mask: np.ndarray) -> tuple[list[int], int]:
    """Union-find over horizontal runs, so no per-pixel Python loop is needed."""
    parent: list[int] = []

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    previous: list[tuple[int, int, int]] = []
    runs_by_row: list[list[tuple[int, int, int]]] = []
    for y in range(mask.shape[0]):
        row = mask[y]
        diff = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        current: list[tuple[int, int, int]] = []
        for start, end in zip(starts, ends):
            label = len(parent)
            parent.append(label)
            current.append((int(start), int(end), label))
        for start, end, label in current:
            for prev_start, prev_end, prev_label in previous:
                if start < prev_end and prev_start < end:
                    union(label, prev_label)
        runs_by_row.append(current)
        previous = current

    pixel_labels = [0] * int(mask.size)
    for y, runs in enumerate(runs_by_row):
        for start, end, label in runs:
            root = find(label)
            for x in range(start, end):
                pixel_labels[y * mask.shape[1] + x] = root + 1
    return pixel_labels, len(parent)


def build_table(subset: dict, sam_dir: Path, polygon_dir: Path, gt_dir: Path) -> list[dict]:
    categories = {int(c["id"]): str(c["name"]) for c in subset["categories"]}

    def records(directory: Path) -> dict[int, dict]:
        return {
            int(json.loads(path.read_text())["ann_id"]): json.loads(path.read_text())
            for path in sorted((directory / "records").glob("*.json"))
        }

    sam = records(sam_dir)
    polygon = records(polygon_dir)
    shared = sorted(set(sam) & set(polygon))

    rows: list[dict] = []
    for ann_id in shared:
        s, p = sam[ann_id], polygon[ann_id]
        image_id = int(s["image_id"])
        gt = load_mask(gt_dir / str(image_id) / f"{ann_id}.png")
        m_sam = load_mask(sam_dir / "predictions" / f"{ann_id}.png")
        m_poly = load_mask(polygon_dir / "predictions" / f"{ann_id}.png")
        rows.append(
            {
                "ann_id": ann_id,
                "image_id": image_id,
                "category": categories.get(int(s["category_id"]), str(s["category_id"])),
                "iou_sam2": float(s["iou"]),
                "iou_outline": float(p["iou"]),
                "iou_methods": iou(m_sam, m_poly),
                "dice_sam2": float(s["dice"]),
                "dice_outline": float(p["dice"]),
                "relative_area": float(gt.sum()) / gt.size,
                "parts_gt": count_parts(gt),
                "parts_sam2": count_parts(m_sam),
                "parts_outline": count_parts(m_poly),
                "points": len(s["prompts"].get("points", [])),
                "box": bool(s["prompts"].get("box")),
                "trials": int(s.get("inference_runs") or 0),
                "inference_seconds": s.get("inference_seconds"),
                "elapsed_sam2": float(s["elapsed_seconds"]),
                "elapsed_outline": float(p["elapsed_seconds"]),
                "outline_mode": str(p["prompts"].get("mode", "")),
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    def mean(values):
        values = list(values)
        return statistics.fmean(values) if values else None

    def median(values):
        values = list(values)
        return statistics.median(values) if values else None

    disagreement = [
        row for row in rows if row["iou_methods"] > max(row["iou_sam2"], row["iou_outline"]) + 0.02
    ]
    multipart = [row for row in rows if row["parts_gt"] > 1]
    single = [row for row in rows if row["parts_gt"] == 1]

    def bucket(row):
        area = row["relative_area"]
        if area < 0.01:
            return "under 1% of frame"
        if area < 0.10:
            return "1-10% of frame"
        return "over 10% of frame"

    by_bucket = collections.defaultdict(list)
    by_category = collections.defaultdict(list)
    for row in rows:
        by_bucket[bucket(row)].append(row)
        by_category[row["category"]].append(row)

    latencies = [
        row["inference_seconds"] / row["trials"]
        for row in rows
        if row["inference_seconds"] and row["trials"]
    ]
    return {
        "objects": len(rows),
        "images": len({row["image_id"] for row in rows}),
        "categories": len({row["category"] for row in rows}),
        "iou_sam2_mean": mean(row["iou_sam2"] for row in rows),
        "iou_outline_mean": mean(row["iou_outline"] for row in rows),
        "iou_sam2_median": median(row["iou_sam2"] for row in rows),
        "iou_outline_median": median(row["iou_outline"] for row in rows),
        "dice_sam2_mean": mean(row["dice_sam2"] for row in rows),
        "dice_outline_mean": mean(row["dice_outline"] for row in rows),
        "iou_methods_mean": mean(row["iou_methods"] for row in rows),
        "iou_methods_median": median(row["iou_methods"] for row in rows),
        "seconds_sam2_mean": mean(row["elapsed_sam2"] for row in rows),
        "seconds_outline_mean": mean(row["elapsed_outline"] for row in rows),
        "seconds_sam2_median": median(row["elapsed_sam2"] for row in rows),
        "seconds_outline_median": median(row["elapsed_outline"] for row in rows),
        "points_mean": mean(row["points"] for row in rows),
        "boxes_used": sum(1 for row in rows if row["box"]),
        "trials_mean": mean(row["trials"] for row in rows),
        "latency_per_trial_mean": mean(latencies),
        "outline_modes": dict(collections.Counter(row["outline_mode"] for row in rows)),
        "disagreement_count": len(disagreement),
        "disagreement_iou_sam2": mean(row["iou_sam2"] for row in disagreement),
        "disagreement_iou_outline": mean(row["iou_outline"] for row in disagreement),
        "disagreement_iou_methods": mean(row["iou_methods"] for row in disagreement),
        "multipart_count": len(multipart),
        "multipart_iou_sam2": mean(row["iou_sam2"] for row in multipart),
        "multipart_iou_outline": mean(row["iou_outline"] for row in multipart),
        "single_iou_sam2": mean(row["iou_sam2"] for row in single),
        "single_iou_outline": mean(row["iou_outline"] for row in single),
        "multipart_parts_sam2_mean": mean(row["parts_sam2"] for row in multipart),
        "multipart_parts_gt_mean": mean(row["parts_gt"] for row in multipart),
        "scale": {
            name: {
                "objects": len(group),
                "iou_sam2": mean(row["iou_sam2"] for row in group),
                "iou_outline": mean(row["iou_outline"] for row in group),
            }
            for name, group in sorted(by_bucket.items())
        },
        "per_category": {
            name: {
                "objects": len(group),
                "iou_sam2": mean(row["iou_sam2"] for row in group),
                "iou_outline": mean(row["iou_outline"] for row in group),
            }
            for name, group in sorted(by_category.items())
        },
    }


def write_outputs(rows: list[dict], summary: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    summary_path = out_dir / "analysis.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    written.append(summary_path)

    table_path = out_dir / "objects.csv"
    with table_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    written.append(table_path)
    return written


def print_summary(summary: dict) -> None:
    print(f"{summary['objects']} objects across {summary['images']} images, "
          f"{summary['categories']} categories")
    print(
        f"IoU   SAM2 {summary['iou_sam2_mean']:.3f} "
        f"(median {summary['iou_sam2_median']:.3f}) | outline "
        f"{summary['iou_outline_mean']:.3f} (median {summary['iou_outline_median']:.3f})"
    )
    print(
        f"Dice  SAM2 {summary['dice_sam2_mean']:.3f} | "
        f"outline {summary['dice_outline_mean']:.3f}"
    )
    print(f"the two methods agree with each other at {summary['iou_methods_mean']:.3f} "
          f"(median {summary['iou_methods_median']:.3f})")
    print(f"time  SAM2 {summary['seconds_sam2_mean']:.1f}s | outline "
          f"{summary['seconds_outline_mean']:.1f}s")
    print(f"effort: {summary['points_mean']:.1f} points/object, {summary['trials_mean']:.1f} "
          f"generations/object, {summary['latency_per_trial_mean']:.2f}s per generation")
    print(f"ground truth vs both methods: {summary['disagreement_count']} objects where the "
          f"methods agree with each other better than with GT "
          f"(sam2 {summary['disagreement_iou_sam2']:.3f}, outline "
          f"{summary['disagreement_iou_outline']:.3f}, between methods "
          f"{summary['disagreement_iou_methods']:.3f})")
    print(f"multi-part ground truth: {summary['multipart_count']} objects, SAM2 "
          f"{summary['multipart_iou_sam2']:.3f} vs outline {summary['multipart_iou_outline']:.3f}")
    print("by object size:")
    for name, stats in summary["scale"].items():
        print(f"  {name}: n={stats['objects']} SAM2 {stats['iou_sam2']:.3f} "
              f"outline {stats['iou_outline']:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam2", type=Path, default=ROOT / "data/evaluation")
    parser.add_argument("--polygon", type=Path, default=ROOT / "data/evaluation_polygon")
    parser.add_argument("--gt", type=Path, default=ROOT / "data/gt_masks")
    parser.add_argument(
        "--subset", type=Path, default=ROOT / "data/coco_subset/annotations/subset.json"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data/reports/m2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subset = json.loads(args.subset.read_text())
    rows = build_table(subset, args.sam2, args.polygon, args.gt)
    if not rows:
        raise SystemExit("No paired records found; annotate something first.")
    summary = summarise(rows)
    for path in write_outputs(rows, summary, args.out):
        print(f"wrote {path}")
    print_summary(summary)


if __name__ == "__main__":
    main()