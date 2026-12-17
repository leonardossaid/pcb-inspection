"""ROI extraction with safe boundary clamping and threshold-based classification."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from src.config import InspectionStatus, RoiSpec


def extract_rois(aligned_bgr: np.ndarray, rois: Sequence[RoiSpec]) -> dict[str, np.ndarray]:
    """Extract named ROI crops from an aligned PCB image with safe border clamping.

    Args:
        aligned_bgr: Aligned 2D or 3D image array (H, W[, C]).
        rois: Sequence of RoiSpec definitions.

    Returns:
        Dictionary mapping each `roi.name` to its cropped numpy array copy.

    Raises:
        ValueError: If `aligned_bgr` has invalid dimensions, ROI names duplicate,
            ROI specs have non-positive dimensions, or a clamped crop has zero area.
    """
    if not isinstance(aligned_bgr, np.ndarray) or aligned_bgr.ndim not in (2, 3):
        raise ValueError("aligned_bgr must be a 2D or 3D numpy array.")

    if aligned_bgr.size == 0:
        raise ValueError("aligned_bgr cannot be empty.")

    img_h, img_w = aligned_bgr.shape[:2]
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"Invalid image dimensions: ({img_h}, {img_w}).")

    crops: dict[str, np.ndarray] = {}
    for roi in rois:
        if roi.name in crops:
            raise ValueError(f"Duplicate ROI name encountered: '{roi.name}'.")
        if roi.width <= 0 or roi.height <= 0:
            raise ValueError(
                f"ROI '{roi.name}' must have positive dimensions, got ({roi.width}, {roi.height})."
            )

        x1 = max(0, min(int(roi.x), img_w))
        y1 = max(0, min(int(roi.y), img_h))
        x2 = max(0, min(int(roi.x + roi.width), img_w))
        y2 = max(0, min(int(roi.y + roi.height), img_h))

        crop_w = x2 - x1
        crop_h = y2 - y1
        if crop_w <= 0 or crop_h <= 0:
            raise ValueError(
                f"ROI '{roi.name}' ({roi.x}, {roi.y}, {roi.width}, {roi.height}) "
                f"lies outside image bounds ({img_w}x{img_h}) after clamping."
            )

        crops[roi.name] = aligned_bgr[y1:y2, x1:x2].copy()

    return crops


def classify_score(score: float, roi: RoiSpec) -> InspectionStatus:
    """Classify an anomaly score into PASS, REVIEW, or FAIL according to ROI thresholds."""
    numeric_score = float(score)
    if math.isnan(numeric_score):
        raise ValueError("Anomaly score cannot be NaN.")

    if numeric_score >= roi.fail_threshold:
        return "FAIL"
    if numeric_score >= roi.review_threshold:
        return "REVIEW"
    return "PASS"
