"""T3 tooling: pocket labels, the acceptance verdict, parameter grids and pre-labelling."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_processing.errors import ConfigurationError
from vision_processing.evaluation import prelabel
from vision_processing.evaluation.benchmark import (
    AcceptanceCriteria,
    expand_grid,
    main,
    run_benchmark,
)
from vision_processing.evaluation.dataset import Dataset
from vision_processing.service import build_service
from vision_processing.settings import Settings

# A 1x2 pocket grid over the whole image: a bright block in a cell fills that pocket.
POCKETS_PIPELINE = """\
id: pockets
steps:
  - id: threshold
    op: segment.threshold@1
    params: { method: fixed, value: 127 }
    outputs: { image: mask }
  - id: pockets
    op: tray.pockets@1
    params: { rows: 1, cols: 2, pocket_size: 1.0, min_fill: 0.1 }
"""
# The quality gate rejects the flat image; the others are counted by contours.
GATED_PIPELINE = """\
id: gated
steps:
  - op: quality.check@1
  - op: segment.threshold@1
    params: { method: fixed, value: 127 }
    outputs: { image: mask }
  - id: count
    op: count.contours@1
    params: { min_area: 50 }
"""


def pockets_image(left: bool, right: bool) -> np.ndarray:
    image = np.full((100, 200), 20, np.uint8)
    if left:
        image[30:70, 30:70] = 230
    if right:
        image[30:70, 130:170] = 230
    return image


def blocks_image(blocks: int) -> np.ndarray:
    image = np.full((100, 200), 20, np.uint8)
    for index in range(blocks):
        image[30:60, 10 + 45 * index : 40 + 45 * index] = 230
    return image


def write_dataset(root: Path, images: dict[str, np.ndarray], labels: list[dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        cv2.imwrite(str(root / name), image)
    (root / "labels.json").write_text(json.dumps({"images": labels}), encoding="utf-8")
    return root


@pytest.fixture
def pipelines_dir(tmp_path: Path) -> Path:
    root = tmp_path / "pipelines"
    root.mkdir()
    (root / "pockets.yaml").write_text(POCKETS_PIPELINE, encoding="utf-8")
    (root / "gated.yaml").write_text(GATED_PIPELINE, encoding="utf-8")
    return root


@pytest.fixture
def service(pipelines_dir: Path):  # type: ignore[no-untyped-def]
    return build_service(Settings(_env_file=None, pipelines_dir=pipelines_dir))


@pytest.fixture
def pocket_dataset(tmp_path: Path) -> Path:
    return write_dataset(
        tmp_path / "pockets",
        {"a.png": pockets_image(True, False), "b.png": pockets_image(True, False)},
        [
            {"file": "a.png", "pockets": [["filled", "empty"]]},
            # Labelled with both pockets filled: one pocket is reported wrongly.
            {"file": "b.png", "pockets": [["filled", "filled"]]},
        ],
    )


# --- pocket labels ------------------------------------------------------------------------


def test_pocket_labels_give_the_true_count(pocket_dataset: Path) -> None:
    dataset = Dataset.load(pocket_dataset)

    assert [image.true_count for image in dataset.images] == [1, 2]


@pytest.mark.parametrize(
    "entry",
    [
        {"file": "a.png", "pockets": [["filled", "empty"], ["filled"]]},  # ragged grid
        {"file": "a.png", "pockets": [["full"]]},  # unknown state
        {"file": "a.png", "pockets": []},
        {"file": "a.png", "pockets": [["filled", "empty"]], "count": 2},  # disagrees
        {"file": "a.png", "pockets": [["filled"]], "objects": [{"bbox": [0, 0, 1, 1]}]},
    ],
)
def test_invalid_pocket_labels_are_rejected(tmp_path: Path, entry: dict) -> None:
    root = write_dataset(tmp_path / "ds", {"a.png": pockets_image(True, False)}, [entry])

    with pytest.raises(ConfigurationError, match="schema"):
        Dataset.load(root)


def test_benchmark_scores_every_pocket(service, pocket_dataset: Path) -> None:  # type: ignore[no-untyped-def]
    report = run_benchmark(service, Dataset.load(pocket_dataset), ["pockets"])

    [result] = report.pipelines
    assert result.pockets is not None
    assert (result.pockets["pockets"], result.pockets["accuracy"]) == (4, 0.75)
    assert result.pockets["trays_all_correct"] == 0.5
    assert result.pockets["confusion"] == {
        "empty": {"empty": 1},
        "filled": {"filled": 2, "empty": 1},
    }
    assert [o.pockets_wrong for o in result.per_image] == [0, 1]


def test_pocket_grid_unlike_the_labels_is_flagged(service, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    root = write_dataset(
        tmp_path / "ds",
        {"a.png": pockets_image(True, False)},
        [{"file": "a.png", "pockets": [["filled", "empty", "empty"]]}],
    )

    report = run_benchmark(service, Dataset.load(root), ["pockets"])

    assert report.pipelines[0].per_image[0].error_code == "POCKET_GRID_MISMATCH"


# --- acceptance verdict ---------------------------------------------------------------------


@pytest.fixture
def gated_dataset(tmp_path: Path) -> Path:
    return write_dataset(
        tmp_path / "gated",
        {
            "two.png": blocks_image(2),
            "three.png": blocks_image(3),
            "wrong.png": blocks_image(1),
            "flat.png": np.full((100, 200), 128, np.uint8),
        },
        [
            {"file": "two.png", "count": 2},
            {"file": "three.png", "count": 3},
            {"file": "wrong.png", "count": 2},
            {"file": "flat.png", "count": 0},
        ],
    )


def test_quality_rejects_are_kept_apart_from_accuracy(service, gated_dataset: Path) -> None:  # type: ignore[no-untyped-def]
    criteria = AcceptanceCriteria(min_images=4, min_exact=0.6, max_reject=0.3, max_p95_ms=10_000)

    report = run_benchmark(service, Dataset.load(gated_dataset), ["gated"], criteria=criteria)

    verdict = report.pipelines[0].acceptance
    assert (verdict["rejected"], verdict["reject_rate"]) == (1, 0.25)
    assert verdict["exact_rate"] == pytest.approx(2 / 3, abs=1e-4)  # of the 3 not rejected
    assert verdict["checks"] == {"images": True, "exact": True, "reject": True, "latency": True}
    assert verdict["passed"] is True


def test_default_criteria_are_those_of_the_design(service, gated_dataset: Path) -> None:  # type: ignore[no-untyped-def]
    report = run_benchmark(service, Dataset.load(gated_dataset), ["gated"])

    verdict = report.pipelines[0].acceptance
    assert verdict["criteria"] == {
        "min_images": 200,
        "min_exact": 0.995,
        "max_reject": 0.01,
        "max_p95_ms": 300.0,
    }
    assert verdict["checks"]["images"] is False
    assert verdict["checks"]["exact"] is False
    assert verdict["checks"]["reject"] is False
    assert verdict["passed"] is False


def test_failures_other_than_quality_count_as_wrong(service, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    root = write_dataset(
        tmp_path / "ds",
        {"two.png": blocks_image(2)},
        [{"file": "two.png", "count": 2}, {"file": "broken.png", "count": 1}],
    )
    (root / "broken.png").write_bytes(b"not an image")
    criteria = AcceptanceCriteria(min_images=1, min_exact=0.5, max_reject=0, max_p95_ms=10_000)

    report = run_benchmark(service, Dataset.load(root), ["gated"], criteria=criteria)

    verdict = report.pipelines[0].acceptance
    assert (verdict["rejected"], verdict["exact_rate"], verdict["passed"]) == (0, 0.5, True)


# --- parameter grid -------------------------------------------------------------------------


def test_grid_expands_into_every_combination_over_the_base() -> None:
    sets = expand_grid(
        {"count": {"min_area": 50}, "other": {"x": 1}},
        {"count": {"min_area": [10, 20]}, "threshold": {"value": [100, 150]}},
    )

    assert sets == [
        {"count": {"min_area": 10}, "other": {"x": 1}, "threshold": {"value": 100}},
        {"count": {"min_area": 10}, "other": {"x": 1}, "threshold": {"value": 150}},
        {"count": {"min_area": 20}, "other": {"x": 1}, "threshold": {"value": 100}},
        {"count": {"min_area": 20}, "other": {"x": 1}, "threshold": {"value": 150}},
    ]


@pytest.mark.parametrize(
    "grid",
    [
        {"count": {"min_area": []}},
        {"count": {"min_area": 5}},
        {"count": [1]},
        {"a": {"v": list(range(20))}, "b": {"v": list(range(20))}},  # 400 > the cap
    ],
)
def test_invalid_grids_are_rejected(grid: dict) -> None:
    with pytest.raises(ValueError):
        expand_grid({}, grid)


def test_cli_grid_runs_each_combination_and_names_the_best(
    pipelines_dir: Path, gated_dataset: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    output = tmp_path / "report.json"

    code = main(
        [
            "--dataset", str(gated_dataset),
            "--pipeline", "gated",
            "--pipelines-dir", str(pipelines_dir),
            "--grid", '{"count": {"min_area": [50, 5000]}}',
            "--output", str(output),
        ]
    )  # fmt: skip

    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [p["overrides"] for p in report["pipelines"]] == [
        {"count": {"min_area": 50}},
        {"count": {"min_area": 5000}},
    ]
    out = capsys.readouterr().out
    assert 'best: gated {"count": {"min_area": 50}}' in out


def test_cli_rejects_a_bad_grid(pipelines_dir: Path, gated_dataset: Path) -> None:
    grid = '{"count": {"min_area": 5}}'
    args = ["--dataset", str(gated_dataset), "--pipeline", "gated",
            "--pipelines-dir", str(pipelines_dir), "--grid", grid]  # fmt: skip

    assert main(args) == 2


# --- pre-labelling --------------------------------------------------------------------------


def test_prelabel_writes_a_draft_the_benchmark_accepts(
    pipelines_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "unlabelled"
    root.mkdir()
    cv2.imwrite(str(root / "a.png"), pockets_image(True, False))
    cv2.imwrite(str(root / "b.jpg"), pockets_image(True, True))
    (root / "notes.txt").write_text("not an image", encoding="utf-8")
    (root / "c.png").write_bytes(b"corrupt")

    code = prelabel.main(
        ["--images", str(root), "--pipeline", "pockets", "--pipelines-dir", str(pipelines_dir)]
    )

    assert code == 0
    draft = json.loads((root / "labels.draft.json").read_text(encoding="utf-8"))
    assert draft == {
        "images": [
            {"file": "a.png", "pockets": [["filled", "empty"]]},
            {"file": "b.jpg", "pockets": [["filled", "filled"]]},
        ]
    }
    assert "c.png: IMAGE_INVALID" in capsys.readouterr().err
    # Reviewed and renamed, the draft is a dataset.
    (root / "labels.draft.json").rename(root / "labels.json")
    assert len(Dataset.load(root).images) == 2


def test_prelabel_writes_counts_for_counting_pipelines(pipelines_dir: Path, tmp_path: Path) -> None:
    root = tmp_path / "unlabelled"
    root.mkdir()
    cv2.imwrite(str(root / "two.png"), blocks_image(2))
    output = tmp_path / "draft.json"

    code = prelabel.main(
        [
            "--images",
            str(root),
            "--pipeline",
            "gated",
            "--pipelines-dir",
            str(pipelines_dir),
            "--output",
            str(output),
        ]
    )

    assert code == 0
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "images": [{"file": "two.png", "count": 2}]
    }


def test_prelabel_does_not_overwrite_without_force(pipelines_dir: Path, tmp_path: Path) -> None:
    root = tmp_path / "unlabelled"
    root.mkdir()
    cv2.imwrite(str(root / "two.png"), blocks_image(2))
    draft = root / "labels.draft.json"
    draft.write_text("keep", encoding="utf-8")
    args = ["--images", str(root), "--pipeline", "gated", "--pipelines-dir", str(pipelines_dir)]

    assert prelabel.main(args) == 2
    assert draft.read_text(encoding="utf-8") == "keep"
    assert prelabel.main([*args, "--force"]) == 0


@pytest.mark.parametrize("content", [{}, {"bad.png": b"corrupt"}])
def test_prelabel_without_any_labelled_image_fails(
    pipelines_dir: Path, tmp_path: Path, content: dict
) -> None:
    root = tmp_path / "unlabelled"
    root.mkdir()
    for name, data in content.items():
        (root / name).write_bytes(data)
    args = ["--images", str(root), "--pipeline", "gated", "--pipelines-dir", str(pipelines_dir)]

    assert prelabel.main(args) != 0
    assert not (root / "labels.draft.json").exists()


# --- review findings ------------------------------------------------------------------------


def test_right_count_with_wrong_pockets_is_not_exact(service, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    root = write_dataset(
        tmp_path / "ds",
        {"a.png": pockets_image(True, False)},
        [{"file": "a.png", "pockets": [["empty", "filled"]]}],  # count 1 is right; pockets swapped
    )
    criteria = AcceptanceCriteria(min_images=1, min_exact=0.5, max_reject=0, max_p95_ms=10_000)

    report = run_benchmark(service, Dataset.load(root), ["pockets"], criteria=criteria)

    [result] = report.pipelines
    assert result.count["exact_accuracy"] == 1.0
    assert result.per_image[0].pockets_wrong == 2
    assert (result.acceptance["exact_rate"], result.acceptance["passed"]) == (0.0, False)


def test_best_run_is_not_one_where_every_image_failed(
    pipelines_dir: Path, pocket_dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # cols 3 does not match the labelled 1x2 grid: every image fails, so its count metrics
    # cover no image (MAE 0). cols 2 runs, but min_fill 0.9 reports every pocket empty.
    grid = '{"pockets": {"cols": [3, 2], "min_fill": [0.9]}}'

    code = main(["--dataset", str(pocket_dataset), "--pipeline", "pockets",
                 "--pipelines-dir", str(pipelines_dir), "--grid", grid])  # fmt: skip

    assert code == 0
    assert 'best: pockets {"pockets": {"cols": 2, "min_fill": 0.9}}' in capsys.readouterr().out


@pytest.mark.parametrize(
    "grid",
    [
        '{"treshold": {"value": [100, 150]}}',  # misspelt step
        '{"threshold": {"value": [100, 999]}}',  # out of range in one combination
    ],
)
def test_grid_that_cannot_compile_fails_before_any_image(
    pipelines_dir: Path, pocket_dataset: Path, grid: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--dataset", str(pocket_dataset), "--pipeline", "pockets",
                 "--pipelines-dir", str(pipelines_dir), "--grid", grid])  # fmt: skip

    assert code == 2
    assert "error" in capsys.readouterr().err


def test_strict_exits_non_zero_unless_a_run_passes(
    pipelines_dir: Path, gated_dataset: Path
) -> None:
    args = ["--dataset", str(gated_dataset), "--pipeline", "gated",
            "--pipelines-dir", str(pipelines_dir), "--strict"]  # fmt: skip

    assert main(args) == 1
    assert main([*args, "--min-images", "4", "--min-exact", "0.6", "--max-reject", "0.3",
                 "--max-p95-ms", "10000"]) == 0  # fmt: skip


def test_prelabel_skips_trays_with_pockets_missing(
    pipelines_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    root = tmp_path / "unlabelled"
    root.mkdir()
    cv2.imwrite(str(root / "a.png"), pockets_image(True, False))
    cv2.imwrite(str(root / "b.png"), pockets_image(True, True))
    reported = iter([[["filled", "missing"]], [["filled", "filled"]]])
    monkeypatch.setattr(prelabel, "pocket_states", lambda *_: next(reported))

    code = prelabel.main(
        ["--images", str(root), "--pipeline", "pockets", "--pipelines-dir", str(pipelines_dir)]
    )

    assert code == 0
    draft = json.loads((root / "labels.draft.json").read_text(encoding="utf-8"))
    assert [entry["file"] for entry in draft["images"]] == ["b.png"]
    assert "a.png: POCKET_GRID_INCOMPLETE" in capsys.readouterr().err


def test_prelabel_reports_an_unwritable_output(pipelines_dir: Path, tmp_path: Path) -> None:
    root = tmp_path / "unlabelled"
    root.mkdir()
    cv2.imwrite(str(root / "two.png"), blocks_image(2))
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where a folder is needed", encoding="utf-8")

    code = prelabel.main(
        [
            "--images",
            str(root),
            "--pipeline",
            "gated",
            "--pipelines-dir",
            str(pipelines_dir),
            "--output",
            str(blocked / "draft.json"),
        ]
    )

    assert code == 2
