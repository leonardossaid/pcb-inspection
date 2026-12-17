"""Unit tests for model evaluation metrics, threshold calibration, and visual report export."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.evaluate_model import (
    compute_binary_metrics,
    compute_pr_curve_and_auc,
    compute_roc_curve_and_auc,
    compute_three_zone_triage,
    evaluate_model,
    find_optimal_thresholds,
)


class _DeterministicTestScorer:
    """Scorer returning mean pixel intensity normalized to [0, 1] for deterministic testing."""

    def score(self, roi_bgr: np.ndarray, reference_bgr: np.ndarray | None = None) -> float:
        del reference_bgr
        return float(np.mean(roi_bgr) / 255.0)


def test_roc_and_pr_auc_perfect_and_partial_separation() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    perfect_scores = np.array([0.05, 0.12, 0.20, 0.75, 0.88, 0.96], dtype=np.float64)

    _, _, roc_auc = compute_roc_curve_and_auc(y_true, perfect_scores)
    _, _, _, pr_auc = compute_pr_curve_and_auc(y_true, perfect_scores)

    assert roc_auc == pytest.approx(1.0, abs=1e-6)
    assert pr_auc == pytest.approx(1.0, abs=1e-6)

    mixed_scores = np.array([0.10, 0.40, 0.70, 0.50, 0.80, 0.95], dtype=np.float64)
    _, _, mixed_roc = compute_roc_curve_and_auc(y_true, mixed_scores)
    assert 0.7 < mixed_roc < 1.0


def test_binary_metrics_and_optimal_thresholds() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    y_scores = np.array([0.08, 0.15, 0.22, 0.52, 0.48, 0.72, 0.85, 0.93], dtype=np.float64)

    m = compute_binary_metrics(y_true, y_scores, threshold=0.60)
    assert m["tp"] == 3
    assert m["fn"] == 1
    assert m["tn"] == 4
    assert m["fp"] == 0
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.75)

    opt = find_optimal_thresholds(y_true, y_scores, target_review_recall=0.95)
    assert opt["recommended_review_threshold"] <= opt["recommended_fail_threshold"]
    assert opt["best_f1_score"] >= 0.85


def test_three_zone_triage_counts_and_rates() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    y_scores = np.array([0.10, 0.20, 0.45, 0.80, 0.15, 0.50, 0.75, 0.92], dtype=np.float64)

    triage = compute_three_zone_triage(
        y_true=y_true,
        y_scores=y_scores,
        review_threshold=0.35,
        fail_threshold=0.65,
    )

    assert triage["good_samples"]["counts"] == {"PASS": 2, "REVIEW": 1, "FAIL": 1}
    assert triage["bad_samples"]["counts"] == {"PASS": 1, "REVIEW": 1, "FAIL": 2}
    assert triage["bad_samples"]["defect_escape_rate"] == pytest.approx(0.25)
    assert triage["bad_samples"]["total_defect_capture_rate"] == pytest.approx(0.75)


def test_evaluate_model_generates_json_csv_and_plots(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset_eval"
    good_dir = dataset_dir / "good"
    bad_dir = dataset_dir / "bad"
    good_dir.mkdir(parents=True)
    bad_dir.mkdir(parents=True)

    for i in range(4):
        dark_good = np.full((64, 64, 3), 25 + i * 10, dtype=np.uint8)
        bright_bad = np.full((64, 64, 3), 200 + i * 10, dtype=np.uint8)
        cv2.imwrite(str(good_dir / f"good_{i}.png"), dark_good)
        cv2.imwrite(str(bad_dir / f"bad_{i}.png"), bright_bad)

    out_dir = tmp_path / "eval_out"
    report = evaluate_model(
        dataset_dir=dataset_dir,
        model_path=tmp_path / "unused.onnx",
        output_dir=out_dir,
        review_threshold=0.35,
        fail_threshold=0.65,
        scorer_override=_DeterministicTestScorer(),
    )

    assert report["ranking_metrics"]["roc_auc"] == pytest.approx(1.0)
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "predictions.csv").is_file()
