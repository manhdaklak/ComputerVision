import pytest

from vision_processing.evaluation.metrics import (
    MatchResult,
    count_metrics,
    detection_metrics,
    iou,
    latency_metrics,
    match_boxes,
)


def test_count_metrics_on_hand_computed_values() -> None:
    metrics = count_metrics(truth=[10, 5, 0, 8], predicted=[10, 3, 1, 9])

    assert metrics.images == 4
    assert metrics.mae == 1.0  # (0 + 2 + 1 + 1) / 4
    assert metrics.bias == 0.0  # (0 - 2 + 1 + 1) / 4
    assert metrics.exact_accuracy == 0.25
    assert metrics.mape == pytest.approx((0 + 0.4 + 0.125) / 3, abs=1e-4)  # zero truth skipped


def test_count_metrics_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        count_metrics([1], [1, 2])


def test_count_metrics_on_empty_input() -> None:
    assert count_metrics([], []).images == 0


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),
        ((0, 0, 10, 10), (5, 0, 10, 10), 50 / 150),
        ((0, 0, 10, 10), (20, 20, 5, 5), 0.0),
        ((0, 0, 0, 0), (0, 0, 0, 0), 0.0),
    ],
)
def test_iou(a, b, expected: float) -> None:  # type: ignore[no-untyped-def]
    assert iou(a, b) == pytest.approx(expected)


def test_matching_is_one_to_one_and_prefers_best_overlap() -> None:
    truth = [(0, 0, 10, 10), (100, 100, 10, 10)]
    predicted = [(1, 0, 10, 10), (0, 1, 10, 10), (300, 300, 10, 10)]

    result = match_boxes(truth, predicted, iou_threshold=0.5)

    assert result == MatchResult(true_positives=1, false_positives=2, false_negatives=1)


def test_detection_metrics_aggregate_over_images() -> None:
    metrics = detection_metrics([MatchResult(3, 1, 0), MatchResult(1, 0, 2)], iou_threshold=0.5)

    assert (metrics.precision, metrics.recall) == (0.8, pytest.approx(4 / 6, abs=1e-4))
    assert metrics.f1 == pytest.approx(2 * 0.8 * (4 / 6) / (0.8 + 4 / 6), abs=1e-4)


def test_latency_percentiles() -> None:
    metrics = latency_metrics([float(v) for v in range(1, 101)])

    assert metrics is not None
    assert (metrics.p50_ms, metrics.max_ms) == (50.5, 100.0)
    assert metrics.p95_ms == pytest.approx(95.05)
    assert latency_metrics([]) is None
