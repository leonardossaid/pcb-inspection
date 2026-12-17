"""Quantitative evaluation, threshold calibration, latency benchmarking, and plots for PCB PatchCore ONNX."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, RoiSpec
from src.roi import classify_score
from src.scorer import AnomalyScorer, HeuristicAnomalyScorer, OnnxAnomalyScorer

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def compute_roc_curve_and_auc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact ROC curve (FPR, TPR) and trapezoidal ROC-AUC handling score ties."""
    labels = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(y_scores, dtype=np.float64)
    if labels.size == 0 or labels.shape != scores.shape:
        raise ValueError("y_true and y_scores must be non-empty 1D arrays of identical shape.")

    pos_total = int(np.sum(labels == 1))
    neg_total = int(np.sum(labels == 0))
    if pos_total == 0 or neg_total == 0:
        raise ValueError("Both normal (0) and anomalous (1) classes must be present for ROC-AUC.")

    desc_idx = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc_idx]
    sorted_labels = labels[desc_idx]

    distinct_indices = np.where(np.diff(sorted_scores))[0]
    threshold_ends = np.r_[distinct_indices, sorted_labels.size - 1]

    tps = np.cumsum(sorted_labels == 1)[threshold_ends]
    fps = np.cumsum(sorted_labels == 0)[threshold_ends]

    tpr = np.r_[0.0, tps / pos_total]
    fpr = np.r_[0.0, fps / neg_total]
    if hasattr(np, "trapezoid"):
        auc = float(np.trapezoid(tpr, fpr))
    else:
        auc = float(np.trapz(tpr, fpr))  # type: ignore[attr-defined]
    return fpr, tpr, auc


def compute_pr_curve_and_auc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute Precision-Recall curve `(precision, recall, thresholds)` and Average Precision."""
    labels = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(y_scores, dtype=np.float64)
    pos_total = int(np.sum(labels == 1))
    if pos_total == 0:
        raise ValueError("At least one positive sample (1) is required for PR-AUC.")

    desc_idx = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc_idx]
    sorted_labels = labels[desc_idx]

    distinct_indices = np.where(np.diff(sorted_scores))[0]
    threshold_ends = np.r_[distinct_indices, sorted_labels.size - 1]

    tps = np.cumsum(sorted_labels == 1)[threshold_ends].astype(np.float64)
    fps = np.cumsum(sorted_labels == 0)[threshold_ends].astype(np.float64)
    thresholds = sorted_scores[threshold_ends]

    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tps / pos_total

    # Prepend anchor (recall=0, precision=1)
    prec_curve = np.r_[1.0, precision]
    rec_curve = np.r_[0.0, recall]
    ap = float(np.sum((rec_curve[1:] - rec_curve[:-1]) * prec_curve[1:]))
    return prec_curve, rec_curve, thresholds, ap


def compute_binary_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute confusion matrix and binary classification metrics at `score >= threshold`."""
    labels = np.asarray(y_true, dtype=np.int32)
    preds = (np.asarray(y_scores, dtype=np.float64) >= threshold).astype(np.int32)

    tp = int(np.sum((labels == 1) & (preds == 1)))
    tn = int(np.sum((labels == 0) & (preds == 0)))
    fp = int(np.sum((labels == 0) & (preds == 1)))
    fn = int(np.sum((labels == 1) & (preds == 0)))
    total = max(1, labels.size)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)

    return {
        "threshold": round(float(threshold), 6),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "f1": round(f1, 6),
        "false_alarm_rate_fpr": round(fpr, 6),
        "defect_escape_rate_fnr": round(fnr, 6),
    }


def find_optimal_thresholds(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    target_review_recall: float = 0.98,
    target_fail_precision: float = 0.85,
) -> dict[str, float]:
    """Calibrate recommended `review_threshold` (high recall) and `fail_threshold` (high precision / F1)."""
    labels = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(y_scores, dtype=np.float64)
    candidates = np.unique(scores)

    best_f1 = -1.0
    best_f1_thresh = 0.5
    best_j = -2.0
    best_j_thresh = 0.5
    high_recall_candidates: list[float] = []
    high_precision_candidates: list[tuple[float, float]] = []  # (f1, thresh)

    for thresh in candidates:
        m = compute_binary_metrics(labels, scores, float(thresh))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_f1_thresh = float(thresh)
        youden_j = m["recall"] - m["false_alarm_rate_fpr"]
        if youden_j > best_j:
            best_j = youden_j
            best_j_thresh = float(thresh)
        if m["recall"] >= target_review_recall:
            high_recall_candidates.append(float(thresh))
        if m["precision"] >= target_fail_precision and m["recall"] >= 0.40:
            high_precision_candidates.append((m["f1"], float(thresh)))

    if high_precision_candidates:
        # Pick threshold with highest F1 among high-precision operating points
        rec_fail = max(high_precision_candidates, key=lambda pair: pair[0])[1]
    else:
        rec_fail = best_f1_thresh

    rec_review = max(high_recall_candidates) if high_recall_candidates else min(best_f1_thresh, 0.35)
    rec_review = min(rec_review, rec_fail)

    return {
        "best_f1_threshold": round(best_f1_thresh, 6),
        "best_f1_score": round(best_f1, 6),
        "youden_j_threshold": round(best_j_thresh, 6),
        "recommended_review_threshold": round(rec_review, 6),
        "recommended_fail_threshold": round(rec_fail, 6),
    }


def compute_three_zone_triage(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    review_threshold: float,
    fail_threshold: float,
) -> dict[str, Any]:
    """Evaluate industrial 3-zone AOI routing (`PASS`, `REVIEW`, `FAIL`) on good vs bad PCBs."""
    dummy_roi = RoiSpec(
        name="eval_roi",
        x=0,
        y=0,
        width=256,
        height=256,
        review_threshold=review_threshold,
        fail_threshold=fail_threshold,
    )
    labels = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(y_scores, dtype=np.float64)
    zones = [classify_score(float(s), dummy_roi) for s in scores]

    good_mask = labels == 0
    bad_mask = labels == 1
    n_good = max(1, int(np.sum(good_mask)))
    n_bad = max(1, int(np.sum(bad_mask)))

    good_zones = [z for z, is_g in zip(zones, good_mask) if is_g]
    bad_zones = [z for z, is_b in zip(zones, bad_mask) if is_b]

    good_counts = {k: good_zones.count(k) for k in ("PASS", "REVIEW", "FAIL")}
    bad_counts = {k: bad_zones.count(k) for k in ("PASS", "REVIEW", "FAIL")}

    return {
        "review_threshold": review_threshold,
        "fail_threshold": fail_threshold,
        "good_samples": {
            "total": int(np.sum(good_mask)),
            "counts": good_counts,
            "auto_pass_rate": round(good_counts["PASS"] / n_good, 6),
            "review_rate": round(good_counts["REVIEW"] / n_good, 6),
            "false_fail_rate": round(good_counts["FAIL"] / n_good, 6),
        },
        "bad_samples": {
            "total": int(np.sum(bad_mask)),
            "counts": bad_counts,
            "defect_escape_rate": round(bad_counts["PASS"] / n_bad, 6),
            "review_catch_rate": round(bad_counts["REVIEW"] / n_bad, 6),
            "auto_fail_rate": round(bad_counts["FAIL"] / n_bad, 6),
            "total_defect_capture_rate": round(
                (bad_counts["REVIEW"] + bad_counts["FAIL"]) / n_bad, 6
            ),
        },
    }


def _save_visual_reports(
    output_dir: Path,
    y_true: np.ndarray,
    y_scores: np.ndarray,
    image_paths: list[Path],
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    prec_curve: np.ndarray,
    rec_curve: np.ndarray,
    pr_auc: float,
    review_threshold: float,
    fail_threshold: float,
    optimal_info: dict[str, float],
    cm_metrics: dict[str, Any],
    triage_configured: dict[str, Any],
) -> list[Path]:
    saved_plots: list[Path] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return saved_plots

    # 1. ROC + PR + Score Distribution Figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)

    axes[0].plot(fpr, tpr, color="#1f77b4", lw=2.2, label=f"PatchCore ONNX (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="gray", lw=1.1, linestyle="--", label="Random")
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate (False Alarm)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(rec_curve, prec_curve, color="#ff7f0e", lw=2.2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall (Defect Catch Rate)")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.0, 1.03)
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)

    good_scores = y_scores[y_true == 0]
    bad_scores = y_scores[y_true == 1]
    bins = np.linspace(0.0, 1.0, 26)
    axes[2].hist(good_scores, bins=bins, alpha=0.65, color="#2ca02c", label="Good (Normal)")
    axes[2].hist(bad_scores, bins=bins, alpha=0.65, color="#d62728", label="Bad (Defective)")
    axes[2].axvline(
        review_threshold,
        color="#f0ad4e",
        linestyle="--",
        lw=2,
        label=f"Review ({review_threshold:.2f})",
    )
    axes[2].axvline(
        fail_threshold,
        color="#b30000",
        linestyle="-",
        lw=2,
        label=f"Fail ({fail_threshold:.2f})",
    )
    axes[2].axvline(
        optimal_info["best_f1_threshold"],
        color="#111111",
        linestyle=":",
        lw=1.8,
        label=f"Best F1 ({optimal_info['best_f1_threshold']:.2f})",
    )
    axes[2].set_title("Anomaly Score Distribution")
    axes[2].set_xlabel("Predicted Anomaly Score [0, 1]")
    axes[2].set_ylabel("Patch Count")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    curves_path = output_dir / "evaluation_curves.png"
    fig.savefig(curves_path)
    plt.close(fig)
    saved_plots.append(curves_path)

    # 2. Confusion Matrix + 3-Zone AOI Triage Breakdown
    fig2, (ax_cm, ax_tri) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    cm = np.array(
        [[cm_metrics["tn"], cm_metrics["fp"]], [cm_metrics["fn"], cm_metrics["tp"]]],
        dtype=np.int32,
    )
    im = ax_cm.imshow(cm, cmap="Blues")
    fig2.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    ax_cm.set_xticks([0, 1], labels=["Pred Normal", "Pred Defective"])
    ax_cm.set_yticks([0, 1], labels=["True Normal", "True Defective"])
    ax_cm.set_title(f"Confusion Matrix @ Optimal F1 ({cm_metrics['threshold']:.3f})")
    for r in range(2):
        for c in range(2):
            ax_cm.text(
                c,
                r,
                str(cm[r, c]),
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if cm[r, c] > cm.max() / 2 else "black",
            )

    categories = ["Good PCBs", "Defective PCBs"]
    g_cnt = triage_configured["good_samples"]["counts"]
    b_cnt = triage_configured["bad_samples"]["counts"]
    g_tot = max(1, triage_configured["good_samples"]["total"])
    b_tot = max(1, triage_configured["bad_samples"]["total"])

    pass_pct = [100 * g_cnt["PASS"] / g_tot, 100 * b_cnt["PASS"] / b_tot]
    rev_pct = [100 * g_cnt["REVIEW"] / g_tot, 100 * b_cnt["REVIEW"] / b_tot]
    fail_pct = [100 * g_cnt["FAIL"] / g_tot, 100 * b_cnt["FAIL"] / b_tot]

    ax_tri.bar(categories, pass_pct, label="PASS", color="#2ca02c")
    ax_tri.bar(categories, rev_pct, bottom=pass_pct, label="REVIEW", color="#f0ad4e")
    ax_tri.bar(
        categories,
        fail_pct,
        bottom=np.array(pass_pct) + np.array(rev_pct),
        label="FAIL",
        color="#d62728",
    )
    ax_tri.set_ylabel("Percentage (%)")
    ax_tri.set_ylim(0, 108)
    ax_tri.set_title(
        f"3-Zone AOI Triage (Review={review_threshold:.2f}, Fail={fail_threshold:.2f})"
    )
    ax_tri.legend(loc="upper right")
    ax_tri.grid(axis="y", alpha=0.25)

    fig2.tight_layout()
    triage_path = output_dir / "triage_and_confusion.png"
    fig2.savefig(triage_path)
    plt.close(fig2)
    saved_plots.append(triage_path)

    # 3. Qualitative Visual Grid (Lowest-scoring Good, Highest-scoring Bad, Hardest cases)
    good_indices = np.where(y_true == 0)[0]
    bad_indices = np.where(y_true == 1)[0]
    if good_indices.size >= 2 and bad_indices.size >= 2:
        top_tn = good_indices[np.argsort(y_scores[good_indices])[:2]]
        hard_good = good_indices[np.argsort(-y_scores[good_indices])[:2]]
        top_tp = bad_indices[np.argsort(-y_scores[bad_indices])[:2]]
        hard_bad = bad_indices[np.argsort(y_scores[bad_indices])[:2]]
        selected = [
            ("Clean TN", top_tn[0]),
            ("Clean TN", top_tn[1]),
            ("Hard Good", hard_good[0]),
            ("Hard Good", hard_good[1]),
            ("Defect TP", top_tp[0]),
            ("Defect TP", top_tp[1]),
            ("Hard Defect", hard_bad[0]),
            ("Hard Defect", hard_bad[1]),
        ]
        fig3, grid_axes = plt.subplots(2, 4, figsize=(13, 6.8), dpi=130)
        for ax, (tag, idx) in zip(grid_axes.ravel(), selected):
            bgr = cv2.imread(str(image_paths[int(idx)]), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ax.set_title(f"{tag} | y={y_true[idx]} | score={y_scores[idx]:.3f}", fontsize=9.5)
            ax.axis("off")
        fig3.tight_layout()
        gallery_path = output_dir / "sample_predictions.png"
        fig3.savefig(gallery_path)
        plt.close(fig3)
        saved_plots.append(gallery_path)

    return saved_plots


def evaluate_model(
    dataset_dir: Path,
    model_path: Path,
    output_dir: Path,
    review_threshold: float = 0.35,
    fail_threshold: float = 0.65,
    scorer_override: AnomalyScorer | None = None,
) -> dict[str, Any]:
    """Run quantitative evaluation over `<dataset_dir>/good` and `<dataset_dir>/bad`."""
    good_dir = dataset_dir / "good"
    bad_dir = dataset_dir / "bad"
    good_files = sorted(
        p for p in good_dir.glob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    bad_files = sorted(
        p for p in bad_dir.glob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    if not good_files or not bad_files:
        raise FileNotFoundError(
            f"Evaluation requires both `{good_dir}` and `{bad_dir}` to contain images "
            f"(found good={len(good_files)}, bad={len(bad_files)})."
        )

    scorer: AnomalyScorer = scorer_override or OnnxAnomalyScorer(model_path)
    scorer_name = type(scorer).__name__

    # Warm-up inference for accurate CPU latency measurement
    warmup_img = cv2.imread(str(good_files[0]), cv2.IMREAD_COLOR)
    for _ in range(5):
        scorer.score(warmup_img)

    image_paths: list[Path] = []
    labels_list: list[int] = []
    scores_list: list[float] = []
    latencies_ms: list[float] = []

    for label, files in ((0, good_files), (1, bad_files)):
        for img_path in files:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            t0 = time.perf_counter()
            pred_score = scorer.score(bgr)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            image_paths.append(img_path)
            labels_list.append(label)
            scores_list.append(float(pred_score))
            latencies_ms.append(elapsed_ms)

    y_true = np.array(labels_list, dtype=np.int32)
    y_scores = np.array(scores_list, dtype=np.float64)
    lat_arr = np.array(latencies_ms, dtype=np.float64)

    fpr, tpr, roc_auc = compute_roc_curve_and_auc(y_true, y_scores)
    prec_curve, rec_curve, _, pr_auc = compute_pr_curve_and_auc(y_true, y_scores)
    optimal = find_optimal_thresholds(y_true, y_scores)

    metrics_at_fail = compute_binary_metrics(y_true, y_scores, fail_threshold)
    metrics_at_review = compute_binary_metrics(y_true, y_scores, review_threshold)
    metrics_at_best_f1 = compute_binary_metrics(y_true, y_scores, optimal["best_f1_threshold"])

    triage_configured = compute_three_zone_triage(y_true, y_scores, review_threshold, fail_threshold)
    triage_calibrated = compute_three_zone_triage(
        y_true,
        y_scores,
        optimal["recommended_review_threshold"],
        optimal["recommended_fail_threshold"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_plots = _save_visual_reports(
        output_dir=output_dir,
        y_true=y_true,
        y_scores=y_scores,
        image_paths=image_paths,
        fpr=fpr,
        tpr=tpr,
        roc_auc=roc_auc,
        prec_curve=prec_curve,
        rec_curve=rec_curve,
        pr_auc=pr_auc,
        review_threshold=review_threshold,
        fail_threshold=fail_threshold,
        optimal_info=optimal,
        cm_metrics=metrics_at_best_f1,
        triage_configured=triage_configured,
    )

    # Save per-patch CSV predictions
    roi_cfg = RoiSpec(
        name="eval",
        x=0,
        y=0,
        width=256,
        height=256,
        review_threshold=review_threshold,
        fail_threshold=fail_threshold,
    )
    csv_path = output_dir / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_path", "ground_truth_label", "anomaly_score", "zone_status", "latency_ms"])
        for path, lbl, sc, lat in zip(image_paths, labels_list, scores_list, latencies_ms):
            writer.writerow([str(path), lbl, f"{sc:.6f}", classify_score(sc, roi_cfg), f"{lat:.3f}"])

    good_scores = y_scores[y_true == 0]
    bad_scores = y_scores[y_true == 1]
    mean_ms = float(np.mean(lat_arr))

    report: dict[str, Any] = {
        "scorer": scorer_name,
        "model_path": str(model_path),
        "dataset_dir": str(dataset_dir),
        "samples": {
            "total": int(y_true.size),
            "good": int(np.sum(y_true == 0)),
            "bad": int(np.sum(y_true == 1)),
        },
        "ranking_metrics": {
            "roc_auc": round(roc_auc, 6),
            "pr_auc": round(pr_auc, 6),
        },
        "score_summary": {
            "good_mean": round(float(np.mean(good_scores)), 6),
            "good_std": round(float(np.std(good_scores)), 6),
            "good_median": round(float(np.median(good_scores)), 6),
            "good_p95": round(float(np.percentile(good_scores, 95)), 6),
            "bad_mean": round(float(np.mean(bad_scores)), 6),
            "bad_std": round(float(np.std(bad_scores)), 6),
            "bad_median": round(float(np.median(bad_scores)), 6),
            "bad_p05": round(float(np.percentile(bad_scores, 5)), 6),
        },
        "threshold_calibration": optimal,
        "binary_metrics": {
            "at_configured_review_threshold": metrics_at_review,
            "at_configured_fail_threshold": metrics_at_fail,
            "at_optimal_f1_threshold": metrics_at_best_f1,
        },
        "three_zone_triage": {
            "configured_thresholds": triage_configured,
            "calibrated_thresholds": triage_calibrated,
        },
        "cpu_latency_benchmark": {
            "mean_ms": round(mean_ms, 3),
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
            "throughput_patches_per_sec": round(1000.0 / max(mean_ms, 1e-6), 2),
        },
        "artifacts": {
            "metrics_json": str(output_dir / "metrics.json"),
            "predictions_csv": str(csv_path),
            "plots": [str(p) for p in saved_plots],
        },
    }

    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def _print_summary(report: dict[str, Any]) -> None:
    rk = report["ranking_metrics"]
    sc = report["score_summary"]
    opt = report["threshold_calibration"]
    bf1 = report["binary_metrics"]["at_optimal_f1_threshold"]
    tri = report["three_zone_triage"]["configured_thresholds"]
    lat = report["cpu_latency_benchmark"]

    print("=" * 72)
    print(f"PCB Anomaly Model Evaluation ({report['scorer']})")
    print("=" * 72)
    print(
        f"Dataset : {report['dataset_dir']} "
        f"(total={report['samples']['total']}, good={report['samples']['good']}, bad={report['samples']['bad']})"
    )
    print(f"ROC-AUC : {rk['roc_auc']:.4f}   |   PR-AUC (AP) : {rk['pr_auc']:.4f}")
    print(
        f"Scores  : Good mean={sc['good_mean']:.3f} ± {sc['good_std']:.3f} (median={sc['good_median']:.3f}) | "
        f"Bad mean={sc['bad_mean']:.3f} ± {sc['bad_std']:.3f} (median={sc['bad_median']:.3f})"
    )
    print("-" * 72)
    print(
        f"Optimal F1 Operating Point (threshold={bf1['threshold']:.3f}):\n"
        f"  F1={bf1['f1']:.4f} | Precision={bf1['precision']:.4f} | Recall={bf1['recall']:.4f} | "
        f"Specificity={bf1['specificity']:.4f} | Accuracy={bf1['accuracy']:.4f}\n"
        f"  Confusion Matrix: TN={bf1['tn']}, FP={bf1['fp']}, FN={bf1['fn']}, TP={bf1['tp']}"
    )
    print("-" * 72)
    g_tri = tri["good_samples"]
    b_tri = tri["bad_samples"]
    print(
        f"3-Zone Triage @ Configured (Review={tri['review_threshold']:.2f}, Fail={tri['fail_threshold']:.2f}):\n"
        f"  Good PCBs -> PASS: {g_tri['counts']['PASS']} ({g_tri['auto_pass_rate']*100:.1f}%), "
        f"REVIEW: {g_tri['counts']['REVIEW']} ({g_tri['review_rate']*100:.1f}%), "
        f"FAIL: {g_tri['counts']['FAIL']} ({g_tri['false_fail_rate']*100:.1f}%)\n"
        f"  Bad PCBs  -> PASS (Escapes): {b_tri['counts']['PASS']} ({b_tri['defect_escape_rate']*100:.1f}%), "
        f"REVIEW: {b_tri['counts']['REVIEW']} ({b_tri['review_catch_rate']*100:.1f}%), "
        f"FAIL: {b_tri['counts']['FAIL']} ({b_tri['auto_fail_rate']*100:.1f}%)\n"
        f"  Total Defect Capture (REVIEW + FAIL): {b_tri['total_defect_capture_rate']*100:.1f}%"
    )
    print(
        f"Calibrated Thresholds Suggestion -> "
        f"review_threshold={opt['recommended_review_threshold']:.3f}, "
        f"fail_threshold={opt['recommended_fail_threshold']:.3f}"
    )
    print("-" * 72)
    print(
        f"CPU Inference Latency : mean={lat['mean_ms']:.2f} ms | P50={lat['p50_ms']:.2f} ms | "
        f"P95={lat['p95_ms']:.2f} ms | Throughput={lat['throughput_patches_per_sec']:.1f} patches/sec"
    )
    print(f"Saved Artifacts       : {report['artifacts']['metrics_json']}")
    for p in report["artifacts"]["plots"]:
        print(f"                        {p}")
    print("=" * 72)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate exported PatchCore ONNX model on a good/bad PCB patch dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "dataset_test",
        help="Path to test dataset containing `good/` and `bad/` subfolders",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "model" / "model.onnx",
        help="Path to exported ONNX model",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "evaluation",
        help="Directory to write metrics.json, predictions.csv, and PNG charts",
    )
    parser.add_argument("--review-threshold", type=float, default=0.35, help="Configured REVIEW threshold")
    parser.add_argument("--fail-threshold", type=float, default=0.65, help="Configured FAIL threshold")
    parser.add_argument(
        "--use-heuristic",
        action="store_true",
        help="Evaluate intrinsic HeuristicAnomalyScorer baseline instead of ONNX model",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dataset_dir = args.dataset_dir
    if not dataset_dir.is_dir():
        fallback = PROJECT_ROOT / "data" / "dataset"
        print(f"[evaluate_model] `{dataset_dir}` not found; falling back to `{fallback}`")
        dataset_dir = fallback

    override = HeuristicAnomalyScorer() if args.use_heuristic else None
    report = evaluate_model(
        dataset_dir=dataset_dir,
        model_path=args.model_path,
        output_dir=args.output_dir,
        review_threshold=args.review_threshold,
        fail_threshold=args.fail_threshold,
        scorer_override=override,
    )
    _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
