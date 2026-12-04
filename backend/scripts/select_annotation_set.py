"""Choose the image set to annotate for a milestone.

Picking images by hand produces a sample nobody can defend: whichever frames came
to mind, usually the easy ones, with categories decided by luck. This selects them
by a stated rule instead, so the report can say how the sample was drawn.

The rule is a greedy set cover with quotas:

1. Cover every scene family before adding a second image to any of them.
2. Then cover as many distinct categories as possible, preferring the categories
   that appear in only one or two subset images.
3. Cap the object-count buckets so the set is not all single-object frames (easy)
   or all crowded scenes (expensive), and seed a couple of single-object images
   because they are the clean, unambiguous cases a report wants to show.
4. Reserve a share of portrait frames so orientation is not fixed.

Everything is deterministic: the same subset and the same flags give the same list.
"""

import argparse
import collections
import json
from pathlib import Path

from app.coco import load_subset

FAMILIES = {
    "transport": {"airplane", "train", "boat", "motorcycle", "bus", "car", "truck"},
    "large animals": {"elephant", "zebra", "giraffe", "cow", "sheep", "horse", "bear"},
    "pets and birds": {"dog", "cat", "bird"},
    "sport equipment": {
        "frisbee",
        "skis",
        "snowboard",
        "skateboard",
        "surfboard",
        "tennis racket",
        "baseball bat",
        "baseball glove",
        "sports ball",
    },
    "food": {
        "banana",
        "apple",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
        "sandwich",
    },
    "kitchen and dining": {
        "bottle",
        "cup",
        "fork",
        "knife",
        "spoon",
        "bowl",
        "wine glass",
        "dining table",
        "microwave",
        "oven",
        "toaster",
        "refrigerator",
        "sink",
    },
    "indoor living": {
        "couch",
        "chair",
        "bed",
        "tv",
        "laptop",
        "keyboard",
        "mouse",
        "clock",
        "vase",
        "book",
        "potted plant",
        "remote",
        "cell phone",
    },
    "street and outdoor": {
        "traffic light",
        "fire hydrant",
        "stop sign",
        "parking meter",
        "bench",
        "umbrella",
        "kite",
        "tie",
        "suitcase",
        "backpack",
        "handbag",
    },
    "tools and personal": {"scissors", "toothbrush", "hair drier"},
}


def _bucket(count: int) -> str:
    return "1" if count == 1 else ("2-4" if count <= 4 else "5+")


def _describe(subset: dict) -> dict[int, dict]:
    categories = {int(c["id"]): str(c["name"]) for c in subset["categories"]}
    per_image: dict[int, list[dict]] = collections.defaultdict(list)
    for annotation in subset["annotations"]:
        per_image[int(annotation["image_id"])].append(annotation)

    image_by_id = {int(image["id"]): image for image in subset["images"]}
    family_of = {
        name: family for family, names in FAMILIES.items() for name in names
    }
    described: dict[int, dict] = {}
    for image_id, annotations in per_image.items():
        image = image_by_id[image_id]
        area = int(image["width"]) * int(image["height"])
        names = sorted({categories[int(a["category_id"])] for a in annotations})
        fractions = [
            (a["bbox"][2] * a["bbox"][3]) / area for a in annotations
        ]
        described[image_id] = {
            "cats": names,
            "families": sorted({family_of[c] for c in names if c in family_of}),
            "count": len(annotations),
            "portrait": int(image["height"]) > int(image["width"]),
            "smallest": min(fractions),
            "largest": max(fractions),
        }
    return described


def select(subset: dict, count: int, portrait_share: float, singles: int) -> list[int]:
    described = _describe(subset)
    category_images = collections.Counter(
        name for entry in described.values() for name in entry["cats"]
    )
    quota = {"1": max(singles, 2), "2-4": max(2, int(count * 0.4)), "5+": count}

    chosen: list[int] = []
    covered: set[str] = set()
    covered_families: set[str] = set()
    used = collections.Counter()

    def gain(image_id: int) -> float:
        entry = described[image_id]
        new_families = [f for f in entry["families"] if f not in covered_families]
        new_categories = [c for c in entry["cats"] if c not in covered]
        rare = sum(1 for c in new_categories if category_images[c] <= 2)
        over = max(0, used[_bucket(entry["count"])] + 1 - quota[_bucket(entry["count"])])
        return 40 * len(new_families) + 10 * len(new_categories) + 5 * rare - 4 * over

    def take(image_id: int) -> None:
        entry = described[image_id]
        chosen.append(image_id)
        covered.update(entry["cats"])
        covered_families.update(entry["families"])
        used[_bucket(entry["count"])] += 1

    for _ in range(singles):
        candidates = [
            image_id
            for image_id, entry in described.items()
            if entry["count"] == 1 and image_id not in chosen
        ]
        if not candidates:
            break
        take(max(candidates, key=gain))

    wanted_portraits = round(count * portrait_share)
    while sum(1 for image_id in chosen if described[image_id]["portrait"]) < wanted_portraits:
        candidates = [
            image_id
            for image_id, entry in described.items()
            if entry["portrait"] and image_id not in chosen
        ]
        if not candidates:
            break
        take(max(candidates, key=gain))

    while len(chosen) < count:
        candidates = [image_id for image_id in described if image_id not in chosen]
        if not candidates:
            break
        take(max(candidates, key=gain))

    return sorted(chosen)


def _markdown(subset: dict, chosen: list[int]) -> str:
    described = _describe(subset)
    categories = {int(c["id"]): str(c["name"]) for c in subset["categories"]}
    per_image: dict[int, list[str]] = collections.defaultdict(list)
    for annotation in subset["annotations"]:
        per_image[int(annotation["image_id"])].append(
            categories[int(annotation["category_id"])]
        )

    total = sum(described[i]["count"] for i in chosen)
    families = sorted({f for i in chosen for f in described[i]["families"]})
    categories_seen = {c for i in chosen for c in described[i]["cats"]}
    lines = [
        "# Annotation set",
        "",
        f"{len(chosen)} images / {total} objects, {len(categories_seen)} distinct "
        f"categories, {len(families)} of {len(FAMILIES)} scene families.",
        "",
        "| # | image id | objects | content | smallest / largest object |",
        "| --- | --- | --- | --- | --- |",
    ]
    for position, image_id in enumerate(chosen, 1):
        entry = described[image_id]
        names = per_image[image_id]
        content = ", ".join(
            f"{name}×{names.count(name)}" if names.count(name) > 1 else name
            for name in dict.fromkeys(names)
        )
        lines.append(
            f"| {position} | {image_id} | {entry['count']} | {content} | "
            f"{entry['smallest'] * 100:.1f}% / {entry['largest'] * 100:.1f}% |"
        )
    missing = sorted(set(FAMILIES) - set(families))
    if missing:
        lines += ["", f"Families not represented: {', '.join(missing)}."]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pick an image set to annotate by covering scene families and categories, "
            "capped by object count and orientation."
        )
    )
    parser.add_argument("--count", type=int, default=20, help="Images to select")
    parser.add_argument(
        "--portrait-share",
        type=float,
        default=0.3,
        help="Fraction of the set that should be portrait frames",
    )
    parser.add_argument(
        "--singles",
        type=int,
        default=2,
        help="Single-object images to seed, for clean examples",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the table here as Markdown instead of only printing it",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subset = load_subset()
    chosen = select(subset, args.count, args.portrait_share, args.singles)
    table = _markdown(subset, chosen)
    print(table)
    print(" ".join(str(image_id) for image_id in chosen))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table, encoding="utf-8")
        print(f"written to {args.out}")
    print(json.dumps({"images": chosen}))


if __name__ == "__main__":
    main()
