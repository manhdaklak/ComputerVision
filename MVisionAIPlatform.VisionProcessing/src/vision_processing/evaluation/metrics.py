"""Technical evaluation metrics: counting error, box matching, pocket states, latency.

Business pass/fail decisions are not made here; these numbers compare algorithms and
pipeline settings against labelled images.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

type Box = tuple[float, float, float, float]
"""x, y, width, height in source-image pixels."""


@dataclass(frozen=True, slots=True)
class CountMetrics:
    images: int
    mae: float
    """Mean absolute count error per image."""
    bias: float
    """Mean signed error (predicted - true): negative means undercounting."""
    exact_accuracy: float
    """Fraction of images counted exactly right."""
    mape: float | None
    """Mean absolute percentage error over images with a non-zero true count."""


def count_metrics(truth: Sequence[int], predicted: Sequence[int]) -> CountMetrics:
    if len(truth) != len(predicted):
        raise ValueError("truth and predicted must have the same length")
    if not truth:
        return CountMetrics(images=0, mae=0.0, bias=0.0, exact_accuracy=0.0, mape=None)
    true = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    error = pred - true
    nonzero = true > 0
    return CountMetrics(
        images=len(true),
        mae=round(float(np.abs(error).mean()), 4),
        bias=round(float(error.mean()), 4),
        exact_accuracy=round(float((error == 0).mean()), 4),
        mape=round(float((np.abs(error[nonzero]) / true[nonzero]).mean()), 4)
        if nonzero.any()
        else None,
    )


def iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    inter_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = inter_w * inter_h
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


@dataclass(frozen=True, slots=True)
class MatchResult:
    true_positives: int
    false_positives: int
    false_negatives: int


def match_boxes(
    truth: Sequence[Box], predicted: Sequence[Box], iou_threshold: float
) -> MatchResult:
    """Greedy one-to-one matching, highest IoU pairs first.

    Predictions carry no score in traditional methods, so this is a fixed-threshold
    precision/recall measure rather than average precision.
    """
    pairs = sorted(
        ((iou(t, p), ti, pi) for ti, t in enumerate(truth) for pi, p in enumerate(predicted)),
        reverse=True,
    )
    used_truth: set[int] = set()
    used_pred: set[int] = set()
    for overlap, ti, pi in pairs:
        if overlap < iou_threshold:
            break
        if ti in used_truth or pi in used_pred:
            continue
        used_truth.add(ti)
        used_pred.add(pi)
    matched = len(used_truth)
    return MatchResult(
        true_positives=matched,
        false_positives=len(predicted) - matched,
        false_negatives=len(truth) - matched,
    )


@dataclass(frozen=True, slots=True)
class DetectionMetrics:
    iou_threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float


def detection_metrics(matches: Sequence[MatchResult], iou_threshold: float) -> DetectionMetrics:
    tp = sum(m.true_positives for m in matches)
    fp = sum(m.false_positives for m in matches)
    fn = sum(m.false_negatives for m in matches)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return DetectionMetrics(
        iou_threshold=iou_threshold,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )


@dataclass(frozen=True, slots=True)
class PocketMetrics:
    pockets: int
    accuracy: float
    """Fraction of pockets whose state was reported right."""
    trays_all_correct: float
    """Fraction of trays with every pocket right."""
    confusion: dict[str, dict[str, int]]
    """Pockets by true state, then by reported state."""


def pocket_metrics(
    truth: Sequence[Sequence[str]], predicted: Sequence[Sequence[str]]
) -> PocketMetrics:
    """Compare pocket states per tray; each tray is a flat, row-by-row list of states."""
    if len(truth) != len(predicted) or any(
        len(t) != len(p) for t, p in zip(truth, predicted, strict=True)
    ):
        raise ValueError("truth and predicted must have the same trays and pockets")
    confusion: dict[str, dict[str, int]] = {}
    right = total = trays_right = 0
    for tray_truth, tray_predicted in zip(truth, predicted, strict=True):
        wrong = 0
        for true_state, reported in zip(tray_truth, tray_predicted, strict=True):
            row = confusion.setdefault(true_state, {})
            row[reported] = row.get(reported, 0) + 1
            wrong += true_state != reported
        total += len(tray_truth)
        right += len(tray_truth) - wrong
        trays_right += wrong == 0
    return PocketMetrics(
        pockets=total,
        accuracy=round(right / total, 4) if total else 0.0,
        trays_all_correct=round(trays_right / len(truth), 4) if truth else 0.0,
        confusion={state: dict(sorted(row.items())) for state, row in sorted(confusion.items())},
    )


@dataclass(frozen=True, slots=True)
class LatencyMetrics:
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


def latency_metrics(durations_ms: Sequence[float]) -> LatencyMetrics | None:
    if not durations_ms:
        return None
    values = np.asarray(durations_ms, dtype=np.float64)
    return LatencyMetrics(
        mean_ms=round(float(values.mean()), 3),
        p50_ms=round(float(np.percentile(values, 50)), 3),
        p95_ms=round(float(np.percentile(values, 95)), 3),
        max_ms=round(float(values.max()), 3),
    )
