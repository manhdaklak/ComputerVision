"""Trays with pockets: the state of every pocket, from a mask of the rectified tray."""

import numpy as np
import pytest
from paths import SHIPPED_PIPELINES_DIR
from pydantic import ValidationError
from synthetic import DOUBLE, EMPTY, FILLED, gray_frame, pocket_tray_scene

from vision_processing.errors import InputValidationError
from vision_processing.objects import ObjectSet
from vision_processing.operations import pockets
from vision_processing.operations.registry import default_registry
from vision_processing.pipeline.catalog import PipelineCatalog
from vision_processing.pipeline.runner import run_pipeline

CATALOG = PipelineCatalog.load(SHIPPED_PIPELINES_DIR, default_registry())
EXPECTED_LABEL = {EMPTY: "empty", FILLED: "filled", DOUBLE: "overfilled"}
MIXED = [
    [FILLED, EMPTY, FILLED, DOUBLE, FILLED, FILLED],
    [FILLED, FILLED, EMPTY, FILLED, FILLED, FILLED],
    [DOUBLE, FILLED, FILLED, FILLED, EMPTY, FILLED],
    [FILLED, FILLED, FILLED, FILLED, FILLED, EMPTY],
]


def evaluate(mask: np.ndarray, **params) -> ObjectSet:  # type: ignore[no-untyped-def]
    return pockets.pockets.execute({"mask": gray_frame(mask)}, params)["objects"]


def grid_mask(fills: list[list[float]], cell: int = 100) -> np.ndarray:
    """Mask of a grid of ``cell``-pixel cells; each holds a centred square of the given fill."""
    rows, cols = len(fills), len(fills[0])
    mask = np.zeros((rows * cell, cols * cell), np.uint8)
    for row in range(rows):
        for col in range(cols):
            side = round(cell * np.sqrt(fills[row][col]))
            start = (cell - side) // 2
            y, x = row * cell + start, col * cell + start
            mask[y : y + side, x : x + side] = 255
    return mask


# --- tray.pockets on masks ---------------------------------------------------------------


def test_pockets_are_reported_in_row_major_order_with_their_state() -> None:
    # pocket_size 1: the whole cell is the pocket, so fill is the fraction drawn.
    found = evaluate(grid_mask([[0.3, 0.0], [0.05, 0.5]]), rows=2, cols=2, pocket_size=1.0)

    assert [(o.attributes["row"], o.attributes["col"]) for o in found.objects] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert [o.label for o in found.objects] == ["filled", "empty", "empty", "filled"]
    assert [o.attributes["fill"] for o in found.objects] == pytest.approx(
        [0.3, 0.0, 0.05, 0.5], abs=0.01
    )
    assert {o.kind for o in found.objects} == {"pocket"}
    assert (found.count, found.label, found.method) == (2, "pocket", "tray.pockets@1")


def test_pocket_outlines_cover_the_pocket_part_of_each_cell() -> None:
    found = evaluate(grid_mask([[0.3, 0.3]]), rows=1, cols=2, pocket_size=0.8)

    first, second = found.objects
    assert (first.bbox.x, first.bbox.y, first.bbox.width, first.bbox.height) == (10, 10, 80, 80)
    assert (second.bbox.x, second.centroid[0]) == (110, pytest.approx(149.5))


def test_area_restricts_the_grid_to_part_of_the_tray() -> None:
    mask = np.zeros((200, 400), np.uint8)
    mask[100:200, 200:300] = 255  # fills the left cell of a grid over the bottom-right half

    found = evaluate(mask, rows=1, cols=2, pocket_size=1.0, area=[0.5, 0.5, 1.0, 1.0])

    assert [o.label for o in found.objects] == ["filled", "empty"]
    assert (found.objects[0].bbox.x, found.objects[0].bbox.y) == (200, 100)


def test_two_parts_in_one_pocket_are_overfilled() -> None:
    mask = np.zeros((100, 100), np.uint8)
    mask[30:70, 15:45] = 255
    mask[30:70, 55:85] = 255

    [pocket] = evaluate(mask, rows=1, cols=1).objects
    [allowed] = evaluate(mask, rows=1, cols=1, max_parts=2).objects

    assert (pocket.label, pocket.attributes["parts"]) == ("overfilled", 2)
    assert allowed.label == "filled"


def test_specks_below_min_part_area_are_not_parts() -> None:
    mask = np.zeros((100, 100), np.uint8)
    mask[25:75, 25:75] = 255
    mask[12:15, 12:15] = 255  # 9 px, far below 5 % of the pocket

    [pocket] = evaluate(mask, rows=1, cols=1).objects

    assert (pocket.label, pocket.attributes["parts"]) == ("filled", 1)


def test_fill_above_max_fill_is_overfilled() -> None:
    found = evaluate(grid_mask([[0.3, 0.9]]), rows=1, cols=2, pocket_size=1.0, max_fill=0.6)

    assert [o.label for o in found.objects] == ["filled", "overfilled"]
    assert found.count == 2


@pytest.mark.parametrize(
    "params",
    [
        {"rows": 0, "cols": 2},
        {"rows": 2},
        {"rows": 2, "cols": 2, "area": [0.5, 0.0, 0.5, 1.0]},
        {"rows": 2, "cols": 2, "area": [0.0, 0.0, 1.2, 1.0]},
        {"rows": 2, "cols": 2, "area": [0.0, 0.0, 1.0]},
        {"rows": 2, "cols": 2, "min_fill": 0.5, "max_fill": 0.4},
        {"rows": 2, "cols": 2, "pocket_size": 0},
    ],
)
def test_invalid_pocket_params(params: dict) -> None:
    with pytest.raises(ValidationError):
        pockets.PocketParams.model_validate(params)


def test_grid_finer_than_the_mask_is_rejected() -> None:
    with pytest.raises(InputValidationError):
        evaluate(np.zeros((20, 20), np.uint8), rows=30, cols=2)


# --- count-pockets pipeline --------------------------------------------------------------


def run_count_pockets(image: np.ndarray) -> ObjectSet:
    return run_pipeline(CATALOG.get("count-pockets").compiled, gray_frame(image)).slots["objects"]


def assert_matches(found: ObjectSet, states: list[list[str]], centres: np.ndarray) -> None:
    labels = [[EXPECTED_LABEL[state] for state in row] for row in states]
    cols = len(states[0])
    assert [o.label for o in found.objects] == [label for row in labels for label in row]
    assert found.count == sum(state != EMPTY for row in states for state in row)
    for index, pocket in enumerate(found.objects):
        row, col = divmod(index, cols)
        assert (pocket.attributes["row"], pocket.attributes["col"]) == (row, col)
        x, y = centres[row, col]
        assert np.hypot(pocket.centroid[0] - x, pocket.centroid[1] - y) < 4


@pytest.mark.parametrize(
    "scene",
    [
        {},
        {"angle": 8.0, "tilt": 0.1},
        {"angle": -12.0},
        {"angle": 15.0},  # larger angles push the tray corners out of the image
        {"contrast": 45, "noise": 8.0},
        {"tray_level": 60, "table_level": 170},  # rim 110: still distinct from the table
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_count_pockets_reports_every_pocket(scene: dict, seed: int) -> None:
    image, centres, _ = pocket_tray_scene(seed, MIXED, **scene)

    assert_matches(run_count_pockets(image), MIXED, centres)


@pytest.mark.parametrize("state", [EMPTY, FILLED])
def test_uniform_trays(state: str) -> None:
    states = [[state] * 6 for _ in range(4)]
    image, centres, _ = pocket_tray_scene(3, states, angle=5.0)

    assert_matches(run_count_pockets(image), states, centres)


def test_fragments_without_a_whole_part_are_not_reported_as_filled() -> None:
    # A broken part, or pieces of a neighbour's part: foreground, but no blob large enough.
    mask = np.zeros((100, 100), np.uint8)
    for y in range(15, 85, 14):
        for x in range(15, 85, 14):
            mask[y : y + 7, x : x + 7] = 255  # 49 px each, below 5 % of the 80x80 pocket

    [pocket] = evaluate(mask, rows=1, cols=1).objects
    found = evaluate(mask, rows=1, cols=1)

    assert pocket.attributes["fill"] >= 0.1
    assert (pocket.label, pocket.attributes["parts"]) == ("fragments", 0)
    assert found.count == 0


def test_pockets_tile_the_area_without_gaps_or_overlaps() -> None:
    found = evaluate(np.zeros((97, 301), np.uint8), rows=3, cols=7, pocket_size=1.0)

    covered = np.zeros((97, 301), np.int32)
    for pocket in found.objects:
        box = pocket.bbox
        covered[int(box.y) : int(box.y + box.height), int(box.x) : int(box.x + box.width)] += 1
    assert (covered == 1).all()


@pytest.mark.parametrize("params", [{"min_fill": 0}, {"min_part_area": 0}])
def test_zero_thresholds_are_rejected(params: dict) -> None:
    with pytest.raises(ValidationError):
        pockets.PocketParams.model_validate({"rows": 2, "cols": 2, **params})


def test_pocket_states_hold_when_the_rim_blends_into_the_table() -> None:
    # tray.locate then finds the inner edge of the rim and the grid shifts by the rim's
    # width; the pocket margin (pocket_size 0.8) must absorb it.
    for seed in range(3):
        image, _, _ = pocket_tray_scene(seed, MIXED, tray_level=60, table_level=115)

        found = run_count_pockets(image)

        assert [o.label for o in found.objects] == [
            EXPECTED_LABEL[state] for row in MIXED for state in row
        ]
