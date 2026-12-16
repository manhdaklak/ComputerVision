"""count-loose: loose parts of any shape and polarity on a textured surface, plus the two
operation features it relies on (median background with objects: any, resize max_side)."""

import cv2
import numpy as np
import pytest
from paths import SHIPPED_PIPELINES_DIR
from synthetic import bgr_frame, gray_frame

from vision_processing.errors import InputValidationError
from vision_processing.operations import counting, preprocess, segment, transform
from vision_processing.operations.registry import default_registry
from vision_processing.pipeline.catalog import PipelineCatalog
from vision_processing.pipeline.runner import run_pipeline

CATALOG = PipelineCatalog.load(SHIPPED_PIPELINES_DIR, default_registry())
HEIGHT, WIDTH = 1200, 1600
SHAPES = ("bolt", "washer", "nut", "shiny_bolt")


def surface(seed: int) -> np.ndarray:
    """Wood-like table: grain stripes, a lighting ramp and sensor noise."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    grain = 10 * np.sin(x / 9 + 3 * np.sin(y / 140)) + 6 * np.sin(x / 31)
    ramp = np.linspace(-25, 25, WIDTH, dtype=np.float32)[None, :]
    noise = rng.normal(0, 4, (HEIGHT, WIDTH))
    return 140 + grain + ramp + noise


def draw_part(
    image: np.ndarray, shape: str, centre: tuple[int, int], angle: float, level: float
) -> None:
    cx, cy = centre
    if shape in ("bolt", "shiny_bolt"):
        box = cv2.boxPoints(((cx, cy), (300, 44), angle)).astype(np.int32)
        part = np.zeros(image.shape, np.uint8)
        cv2.fillPoly(part, [box], 255)
        if shape == "shiny_bolt":
            # A metal shaft: a bright highlight along one half, a dark shadow along the other.
            across = np.radians(angle + 90)
            y, x = np.indices(image.shape)
            side = (x - cx) * np.cos(across) + (y - cy) * np.sin(across) > 0
            image[(part > 0) & side] += 70
            image[(part > 0) & ~side] -= 70
            return
        image[part > 0] += level
    elif shape == "washer":
        ring = np.zeros(image.shape, np.uint8)
        cv2.circle(ring, centre, 70, 255, -1)
        cv2.circle(ring, centre, 28, 0, -1)
        image[ring > 0] += level
    else:  # hexagon nut with a hole
        corners = [
            (
                cx + 60 * np.cos(np.radians(angle + 60 * k)),
                cy + 60 * np.sin(np.radians(angle + 60 * k)),
            )
            for k in range(6)
        ]
        nut = np.zeros(image.shape, np.uint8)
        cv2.fillPoly(nut, [np.array(corners, np.int32)], 255)
        cv2.circle(nut, centre, 24, 0, -1)
        image[nut > 0] += level


def loose_scene(
    seed: int, items: int = 6, shapes: tuple[str, ...] = SHAPES
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Parts spread over a 3 x 4 grid of cells so none touch; each is lighter or darker."""
    rng = np.random.default_rng(seed)
    image = surface(seed)
    cells = rng.permutation(12)[:items]
    centres = []
    for cell in cells:
        row, col = divmod(int(cell), 4)
        centre = (
            200 + col * 400 + int(rng.integers(-30, 31)),
            200 + row * 400 + int(rng.integers(-30, 31)),
        )
        shape = str(rng.choice(shapes))
        level = float(rng.choice([-1, 1]) * rng.uniform(55, 80))
        draw_part(image, shape, centre, float(rng.uniform(0, 180)), level)
        centres.append(centre)
    return np.clip(image, 0, 255).astype(np.uint8), centres


def count_loose(image: np.ndarray):  # type: ignore[no-untyped-def]
    return run_pipeline(CATALOG.get("count-loose").compiled, gray_frame(image)).slots["objects"]


# --- operations ------------------------------------------------------------------------


@pytest.mark.parametrize("colour", [False, True])
def test_flatten_any_brings_out_bright_and_dark_objects_together(colour: bool) -> None:
    ramp = np.tile(np.linspace(80, 200, 400, dtype=np.float32), (300, 1))
    image = ramp.copy()
    for i, x in enumerate(range(50, 400, 70)):
        cv2.circle(image, (x, 150), 20, float(ramp[150, x] + (60 if i % 2 else -60)), -1)
    data = np.clip(image, 0, 255).astype(np.uint8)
    frame = bgr_frame(cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)) if colour else gray_frame(data)

    flat = preprocess.flatten_background.execute(
        {"image": frame}, {"objects": "any", "kernel_size": 101}
    )["image"]
    mask = segment.threshold.execute({"image": flat}, {"method": "otsu"})["image"]

    assert counting.count_contours.execute({"mask": mask}, {"min_area": 300})["objects"].count == 5


@pytest.mark.parametrize(
    ("size", "expected"), [((1200, 1600), (800, 600)), ((600, 400), (400, 600))]
)
def test_resize_max_side_shrinks_but_never_enlarges(
    size: tuple[int, int], expected: tuple[int, int]
) -> None:
    frame = gray_frame(np.zeros(size, np.uint8))

    result = transform.resize.execute({"image": frame}, {"max_side": 800})["image"]

    assert (result.width, result.height) == expected


def test_resize_max_side_maps_coordinates_back() -> None:
    data = np.zeros((1200, 1600), np.uint8)
    cv2.circle(data, (1001, 333), 9, 255, -1)

    result = transform.resize.execute({"image": gray_frame(data)}, {"max_side": 800})["image"]
    ys, xs = np.nonzero(np.asarray(result.data) > 127)
    back = result.to_source_points([(xs.mean(), ys.mean())])[0]

    assert np.hypot(back[0] - 1001, back[1] - 333) < 1.5


@pytest.mark.parametrize("other", [{"scale": 0.5}, {"width": 5}, {"height": 5}])
def test_resize_max_side_excludes_other_size_modes(other: dict[str, float]) -> None:
    with pytest.raises(InputValidationError):
        transform.resize.execute(
            {"image": gray_frame(np.zeros((10, 10), np.uint8))}, {"max_side": 5, **other}
        )


# --- pipeline --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_mixed_parts_of_either_polarity_are_counted_exactly(seed: int) -> None:
    image, centres = loose_scene(seed)

    found = count_loose(image)

    assert found.count == len(centres)
    for x, y in centres:
        nearest = min(np.hypot(o.centroid[0] - x, o.centroid[1] - y) for o in found.objects)
        assert nearest < 25  # source pixels: centroids map back through the resize


def test_long_bolts_are_not_split() -> None:
    image, centres = loose_scene(7, items=8, shapes=("bolt", "shiny_bolt"))

    assert count_loose(image).count == len(centres)


def test_bare_textured_surface_counts_nothing() -> None:
    image, _ = loose_scene(3, items=0)

    assert count_loose(image).count == 0


def test_small_images_are_not_enlarged() -> None:
    image, centres = loose_scene(2)
    small = cv2.resize(image, (800, 600), interpolation=cv2.INTER_AREA)

    assert count_loose(small).count == len(centres)
