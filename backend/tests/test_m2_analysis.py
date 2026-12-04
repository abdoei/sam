import numpy as np

from scripts.m2_analysis import count_parts, iou


def _blank() -> np.ndarray:
    return np.zeros((40, 40), dtype=bool)


def test_one_region_is_one_part() -> None:
    mask = _blank()
    mask[5:20, 5:20] = True

    assert count_parts(mask) == 1


def test_two_separate_regions_are_two_parts() -> None:
    mask = _blank()
    mask[2:10, 2:10] = True
    mask[25:35, 25:35] = True

    assert count_parts(mask) == 2


def test_regions_touching_only_at_a_corner_stay_separate() -> None:
    # 4-connectivity: a diagonal step is not a connection, which matters for masks
    # that follow thin structures.
    mask = _blank()
    mask[2:10, 2:10] = True
    mask[10:18, 10:18] = True

    assert count_parts(mask) == 2


def test_specks_below_the_threshold_are_not_counted_as_parts() -> None:
    mask = _blank()
    mask[5:20, 5:20] = True
    mask[30, 30] = True  # a single pixel of noise

    assert count_parts(mask) == 1
    assert count_parts(mask, min_pixels=1) == 2


def test_an_empty_mask_has_no_parts() -> None:
    assert count_parts(_blank()) == 0


def test_iou_is_symmetric_and_bounded() -> None:
    a = _blank()
    b = _blank()
    a[0:10, 0:10] = True
    b[0:10, 0:20] = True

    assert iou(a, b) == iou(b, a)
    assert iou(a, b) == 0.5
    assert iou(_blank(), _blank()) == 0.0
