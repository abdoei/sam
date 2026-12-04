"""Load and merge annotation results from evaluation directories or exported zips.

Results arrive from several places — this machine's evaluation directories, a
teammate's export archive, an older run kept for comparison. They share a record
format, so they can be merged into one dataset, but only if loading refuses to
silently reconcile disagreements: two records for the same annotation and method
that measured different masks would corrupt any statistic computed from them.

Duplicate handling follows one rule: identical measurements collapse (the same run
exported twice), conflicting ones are an error listing where they came from.

An annotation is identified by annotator, method and annotation id — not by method
and id alone. Three students annotating the same object are three measurements, not
a disagreement, so the annotator is part of the key. It comes from the label the
caller attaches to a source, from the archive manifest the exporter wrote, or
failing both from a neutral placeholder.
"""

import csv
import json
from dataclasses import dataclass, field
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

REQUIRED_RECORD_FIELDS = ("ann_id", "image_id", "category_id", "iou", "dice")
DEFAULT_ANNOTATOR = "unlabelled"


@dataclass
class AnnotationResult:
    ann_id: int
    image_id: int
    category_id: int
    category_name: str
    method: str
    iou: float
    dice: float
    elapsed_seconds: float | None
    source: str
    annotator: str = DEFAULT_ANNOTATOR
    image_width: int | None = None
    image_height: int | None = None
    mask_area: float | None = None

    def identity(self) -> tuple[str, str, int]:
        return (self.annotator, self.method, self.ann_id)

    def signature(self) -> tuple[float, float, float | None]:
        """What must agree for two records to be the same measurement."""
        return (
            round(self.iou, 9),
            round(self.dice, 9),
            None if self.elapsed_seconds is None else round(self.elapsed_seconds, 6),
        )


@dataclass
class Dataset:
    results: list[AnnotationResult] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def by_method(self) -> dict[str, list[AnnotationResult]]:
        grouped: dict[str, list[AnnotationResult]] = {}
        for result in self.results:
            grouped.setdefault(result.method, []).append(result)
        return grouped

    def methods(self) -> list[str]:
        return sorted(self.by_method())

    def by_annotator(self) -> dict[str, list[AnnotationResult]]:
        grouped: dict[str, list[AnnotationResult]] = {}
        for result in self.results:
            grouped.setdefault(result.annotator, []).append(result)
        return grouped

    def annotators(self) -> list[str]:
        return sorted(self.by_annotator())


def _record_to_result(
    record: dict[str, Any],
    method: str,
    source: str,
    category_name: str | None = None,
    annotator: str = DEFAULT_ANNOTATOR,
) -> AnnotationResult:
    missing = [name for name in REQUIRED_RECORD_FIELDS if name not in record]
    if missing:
        raise ValueError(f"{source}: record is missing {', '.join(missing)}")
    elapsed = record.get("elapsed_seconds")
    return AnnotationResult(
        ann_id=int(record["ann_id"]),
        image_id=int(record["image_id"]),
        category_id=int(record["category_id"]),
        category_name=category_name or str(record.get("category_name", "unknown")),
        method=method,
        iou=float(record["iou"]),
        dice=float(record["dice"]),
        elapsed_seconds=None if elapsed is None else float(elapsed),
        source=source,
        annotator=str(record.get("annotator") or annotator),
    )


def load_directory(
    directory: Path,
    method: str | None = None,
    annotator: str = DEFAULT_ANNOTATOR,
) -> list[AnnotationResult]:
    """Read a live evaluation directory (records/*.json plus optional manifest)."""
    records_dir = directory / "records"
    if not records_dir.is_dir():
        raise FileNotFoundError(f"No records directory in {directory}")

    resolved_method = method
    if resolved_method is None:
        # The polygon directory is named evaluation_polygon; the SAM2 one carries no
        # suffix, so the directory name is the only signal available.
        resolved_method = "polygon" if directory.name.endswith("_polygon") else "sam2"

    # Records store only a category id. Names come from the subset, which is the
    # source of truth, falling back to the manifest when it carries them.
    category_names = _subset_category_names()
    manifest = directory / "predictions.csv"
    if manifest.is_file():
        with manifest.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if "category_name" in row and row.get("category_name"):
                    category_names[int(row["ann_id"])] = row["category_name"]

    results: list[AnnotationResult] = []
    for path in sorted(records_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        results.append(
            _record_to_result(
                record,
                resolved_method,
                f"{directory.name}/{path.name}",
                category_names.get(int(record.get("category_id", 0))),
                annotator,
            )
        )
    return results


def _subset_category_names() -> dict[int, str]:
    """Category id to name, from the COCO subset when it is available."""
    try:
        from app.coco import load_subset

        return {
            int(category["id"]): str(category["name"])
            for category in load_subset()["categories"]
        }
    except (FileNotFoundError, ValueError, KeyError):
        return {}


def load_archive(path: Path, annotator: str | None = None) -> list[AnnotationResult]:
    """Read one exported zip, or a bundle of them as the app downloads it.

    The app hands back a single `annotations-all.zip` holding one archive per
    condition, so a bundle is a normal hand-off, not a malformed archive. Nested
    archives are read with their own source label so a skipped or conflicting record
    still names the condition it came from.
    """
    with ZipFile(path) as archive:
        names = archive.namelist()
        if "predictions.json" in names:
            return _read_predictions(archive, path.name, annotator)
        nested = [name for name in names if name.lower().endswith(".zip")]
        if not nested:
            raise ValueError(
                f"{path.name} has no predictions.json and no nested archives"
            )
        results: list[AnnotationResult] = []
        for name in nested:
            with ZipFile(BytesIO(archive.read(name))) as inner:
                results.extend(_read_predictions(inner, f"{path.name}:{name}", annotator))
        return results


def _archive_annotator(manifest: dict[str, Any], annotator: str | None) -> str:
    """Who produced this archive: the caller's label, the manifest, or a placeholder."""
    if annotator:
        return annotator
    recorded = manifest.get("annotator")
    return str(recorded) if recorded else DEFAULT_ANNOTATOR


def _read_predictions(
    archive: ZipFile,
    source_label: str,
    annotator: str | None,
) -> list[AnnotationResult]:
    names = set(archive.namelist())
    if "predictions.json" not in names:
        raise ValueError(f"{source_label} has no predictions.json")
    predictions = json.loads(archive.read("predictions.json"))
    manifest: dict[str, Any] = {}
    if "manifest.json" in names:
        manifest = json.loads(archive.read("manifest.json"))

    method = str(manifest.get("method", "unknown"))
    resolved_annotator = _archive_annotator(manifest, annotator)

    categories = {
        int(category["id"]): category.get("name", "unknown")
        for category in predictions.get("categories", [])
    }
    sizes: dict[int, tuple[int, int]] = {
        int(image["id"]): (int(image["width"]), int(image["height"]))
        for image in predictions.get("images", [])
    }

    results: list[AnnotationResult] = []
    for annotation in predictions.get("annotations", []):
        ann_id = int(annotation["id"])
        provenance = annotation.get("sam2_annotation", {})
        category_id = int(annotation["category_id"])
        image_id = int(annotation["image_id"])
        width, height = sizes.get(image_id, (None, None))
        results.append(
            AnnotationResult(
                ann_id=ann_id,
                image_id=image_id,
                category_id=category_id,
                category_name=categories.get(category_id, "unknown"),
                method=str(provenance.get("method", method)),
                iou=float(provenance["iou"]),
                dice=float(provenance["dice"]),
                elapsed_seconds=(
                    None
                    if provenance.get("elapsed_seconds") is None
                    else float(provenance["elapsed_seconds"])
                ),
                source=f"{source_label}:{ann_id}",
                annotator=resolved_annotator,
                image_width=width,
                image_height=height,
                mask_area=annotation.get("area"),
            )
        )
    return results


def load_csv_manifest(
    path: Path,
    method: str,
    annotator: str = DEFAULT_ANNOTATOR,
) -> list[AnnotationResult]:
    """Read a metrics CSV (as written by the exporter) as a fallback source."""
    text = path.read_text(encoding="utf-8")
    results: list[AnnotationResult] = []
    for row in csv.DictReader(StringIO(text)):
        if not row.get("iou"):
            continue
        results.append(
            _record_to_result(
                row, method, f"{path.name}:{row.get('ann_id')}", annotator=annotator
            )
        )
    return results


def load_source(path: Path, annotator: str | None = None) -> list[AnnotationResult]:
    """Load results from a zip archive, an evaluation directory or a metrics CSV."""
    if path.is_dir():
        return load_directory(path, annotator=annotator or DEFAULT_ANNOTATOR)
    if path.suffix == ".zip":
        return load_archive(path, annotator)
    if path.suffix == ".csv":
        method = "polygon" if "polygon" in path.name else "sam2"
        return load_csv_manifest(path, method, annotator or DEFAULT_ANNOTATOR)
    raise ValueError(f"Unsupported source: {path} (expected a directory, .zip or .csv)")


Source = Path | tuple[Path, str]


def _split_source(item: Source) -> tuple[Path, str | None]:
    if isinstance(item, tuple):
        return item[0], item[1]
    return item, None


def merge(sources: list[Source]) -> Dataset:
    """Merge several sources, refusing to silently reconcile conflicting records.

    A source may carry an annotator label (`(path, "name")`), which separates one
    student's measurements from another's instead of reporting them as a conflict.
    """
    dataset = Dataset()
    seen: dict[tuple[str, str, int], AnnotationResult] = {}

    for item in sources:
        path, annotator = _split_source(item)
        results = load_source(path, annotator)
        dataset.sources.append(str(path))
        for result in results:
            key = result.identity()
            existing = seen.get(key)
            if existing is None:
                seen[key] = result
                dataset.results.append(result)
                continue
            if existing.signature() == result.signature():
                # The same run exported twice; keep one copy.
                continue
            raise ValueError(
                f"Conflicting records for {result.method} annotation {result.ann_id} "
                f"by annotator {result.annotator!r}: "
                f"{existing.source} reports IoU {existing.iou:.4f} in "
                f"{existing.elapsed_seconds}s, while {result.source} reports IoU "
                f"{result.iou:.4f} in {result.elapsed_seconds}s. Export one of them, or "
                f"load them separately, rather than merging incomparable measurements."
            )

    dataset.results.sort(key=lambda item: (item.annotator, item.method, item.ann_id))
    return dataset


def to_rows(dataset: Dataset) -> list[dict[str, Any]]:
    return [
        {
            "annotator": result.annotator,
            "method": result.method,
            "ann_id": result.ann_id,
            "image_id": result.image_id,
            "category_id": result.category_id,
            "category_name": result.category_name,
            "iou": round(result.iou, 6),
            "dice": round(result.dice, 6),
            "elapsed_seconds": (
                None if result.elapsed_seconds is None else round(result.elapsed_seconds, 6)
            ),
            "source": result.source,
        }
        for result in dataset.results
    ]
