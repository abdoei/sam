from scripts.select_annotation_set import FAMILIES, select


def _subset(images):
    """A subset shaped like the real one: images, annotations, categories."""
    names = {
        1: "person",
        2: "airplane",
        3: "dog",
        4: "cup",
        5: "scissors",
        6: "cake",
        7: "bench",
        8: "elephant",
    }
    return {
        "images": [
            {"id": image_id, "file_name": f"{image_id}.jpg", "width": width, "height": height}
            for image_id, (width, height), _ in images
        ],
        "categories": [{"id": key, "name": value} for key, value in names.items()],
        "annotations": [
            {
                "id": image_id * 10 + index,
                "image_id": image_id,
                "category_id": category,
                "bbox": [1.0, 1.0, width * 0.2, height * 0.2],
            }
            for image_id, (width, height), categories in images
            for index, category in enumerate(categories)
        ],
    }


def test_selection_covers_distinct_families_before_repeating_one() -> None:
    subset = _subset(
        [
            (100, (640, 480), [2]),  # transport
            (101, (640, 480), [3]),  # pets and birds
            (102, (480, 640), [4]),  # kitchen
            (103, (640, 480), [5]),  # tools
            (104, (640, 480), [6]),  # food
            (105, (640, 480), [7]),  # street
            (106, (640, 480), [8]),  # large animals
            (107, (640, 480), [1, 2, 3, 4, 5, 6, 7, 8]),  # everything at once
        ]
    )

    chosen = select(subset, count=5, portrait_share=0.0, singles=0)

    families = {
        family
        for image_id in chosen
        for category in _categories_of(subset, image_id)
        for family, names in FAMILIES.items()
        if category in names
    }
    assert len(families) >= 4, "leafing through one family first wastes the set"
    assert len(chosen) == 5


def test_selection_seeds_single_object_images_and_takes_a_portrait() -> None:
    subset = _subset(
        [
            (100, (640, 480), [2]),
            (101, (480, 640), [1]),
            (102, (640, 480), [3, 4, 5]),
            (103, (640, 480), [6]),
            (104, (480, 640), [7]),
        ]
    )

    chosen = select(subset, count=4, portrait_share=0.5, singles=2)

    single_object = [
        image_id for image_id in chosen if len(_categories_of(subset, image_id)) == 1
    ]
    assert len(single_object) >= 1
    portrait = [
        image_id
        for image_id in chosen
        if next(i for i in subset["images"] if i["id"] == image_id)["height"]
        > next(i for i in subset["images"] if i["id"] == image_id)["width"]
    ]
    assert portrait, "an all-landscape set is an avoidable bias"


def test_selection_is_deterministic() -> None:
    subset = _subset(
        [
            (100, (640, 480), [2, 3]),
            (101, (640, 480), [4, 5]),
            (102, (480, 640), [6]),
            (103, (640, 480), [7, 8]),
        ]
    )

    assert select(subset, 3, 0.3, 1) == select(subset, 3, 0.3, 1)


def test_selection_stops_at_the_available_images() -> None:
    subset = _subset([(100, (640, 480), [2])])

    assert select(subset, count=10, portrait_share=0.3, singles=2) == [100]


def _categories_of(subset, image_id: int) -> list[str]:
    names = {category["id"]: category["name"] for category in subset["categories"]}
    return [
        names[annotation["category_id"]]
        for annotation in subset["annotations"]
        if annotation["image_id"] == image_id
    ]
