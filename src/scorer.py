"""Anomaly scorers: lightweight heuristic fallback and ONNX Runtime PatchCore inference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class AnomalyScorer(Protocol):
    """Common interface across local heuristic, ONNX Runtime, or remote AWS endpoints."""

    def score(self, roi_bgr: np.ndarray, reference_bgr: np.ndarray | None = None) -> float:
        """Compute normalized anomaly score in [0.0, 1.0] for an ROI image."""


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("ROI image must be a non-empty numpy array.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Unsupported ROI image shape: {image.shape}")


class HeuristicAnomalyScorer:
    """Fallback scorer for local smoke testing prior to PatchCore training.

    When `reference_bgr` is provided, compares intensity and edge structure against
    the golden ROI. Otherwise computes an intrinsic texture/outlier score in [0, 1].
    """

    def __init__(self, diff_gain: float = 3.5) -> None:
        if diff_gain <= 0:
            raise ValueError("diff_gain must be positive.")
        self.diff_gain = diff_gain

    def score(self, roi_bgr: np.ndarray, reference_bgr: np.ndarray | None = None) -> float:
        bgr = _ensure_bgr(roi_bgr)

        if reference_bgr is not None and reference_bgr.size > 0:
            ref = _ensure_bgr(reference_bgr)
            if bgr.shape[:2] != ref.shape[:2]:
                bgr = cv2.resize(bgr, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LINEAR)

            color_diff = float(np.mean(np.abs(bgr.astype(np.float32) - ref.astype(np.float32)))) / 255.0

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_32F)
            ref_lap = cv2.Laplacian(ref_gray, cv2.CV_32F)
            edge_diff = float(np.mean(np.abs(lap - ref_lap))) / 255.0

            raw = self.diff_gain * (0.65 * color_diff + 0.35 * edge_diff)
            return float(np.clip(raw, 0.0, 1.0))

        # Standalone intrinsic heuristic when no golden crop is passed
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap_energy = float(np.std(cv2.Laplacian(gray, cv2.CV_32F))) / 128.0
        extreme_ratio = float(np.mean((gray < 10) | (gray > 245)))
        raw = 0.5 * min(lap_energy, 1.0) + 0.5 * extreme_ratio
        return float(np.clip(raw, 0.0, 1.0))


class OnnxAnomalyScorer:
    """ONNX Runtime CPU scorer compatible with Anomalib exported PatchCore models."""

    def __init__(
        self,
        model_path: str | Path,
        default_input_size: tuple[int, int] = (256, 256),
        score_transform: Literal["auto", "sigmoid", "clip"] = "auto",
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found at: {path}")

        self.model_path = path
        self.score_transform = score_transform
        self.session = ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()
        if not inputs:
            raise RuntimeError(f"ONNX model at {path} declares no input tensors.")

        primary_input = inputs[0]
        self.input_name: str = primary_input.name
        shape = primary_input.shape

        height, width = default_input_size
        if len(shape) == 4:
            h_dim, w_dim = shape[2], shape[3]
            if isinstance(h_dim, int) and h_dim > 0:
                height = h_dim
            if isinstance(w_dim, int) and w_dim > 0:
                width = w_dim

        self.input_height = height
        self.input_width = width

    def preprocess(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Resize ROI, apply ImageNet RGB normalization, and format as NCHW float32."""
        bgr = _ensure_bgr(roi_bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_LINEAR,
        )
        scaled = resized.astype(np.float32) / 255.0
        normalized = (scaled - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(normalized, (2, 0, 1))
        nchw = np.expand_dims(chw, axis=0)
        return np.ascontiguousarray(nchw, dtype=np.float32)

    def _extract_raw_score(self, outputs: list[np.ndarray]) -> float:
        """Extract scalar anomaly prediction from ONNX outputs (e.g., `pred_score` or map)."""
        output_metas = self.session.get_outputs()

        # Prefer Anomalib's named `pred_score` output if present
        for meta, arr in zip(output_metas, outputs):
            if "score" in meta.name.lower() and np.asarray(arr).size >= 1:
                return float(np.max(arr))

        # Otherwise prefer a scalar / single-element tensor over spatial anomaly maps
        for arr in outputs:
            np_arr = np.asarray(arr)
            if np_arr.size == 1:
                return float(np_arr.reshape(-1)[0])

        return float(np.max(np.asarray(outputs[0])))

    def _normalize_score(self, raw_score: float) -> float:
        if math.isnan(raw_score):
            raise ValueError("ONNX model returned NaN anomaly score.")

        if self.score_transform == "clip":
            return float(np.clip(raw_score, 0.0, 1.0))

        if self.score_transform == "sigmoid":
            clamped = max(-60.0, min(60.0, raw_score))
            return float(1.0 / (1.0 + math.exp(-clamped)))

        # "auto": preserve scores already calibrated to [0, 1]; apply sigmoid otherwise
        if 0.0 <= raw_score <= 1.0:
            return float(raw_score)
        clamped = max(-60.0, min(60.0, raw_score))
        return float(np.clip(1.0 / (1.0 + math.exp(-clamped)), 0.0, 1.0))

    def score(self, roi_bgr: np.ndarray, reference_bgr: np.ndarray | None = None) -> float:
        del reference_bgr  # Unused by PatchCore ONNX inference; kept for protocol symmetry
        input_tensor = self.preprocess(roi_bgr)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        raw_score = self._extract_raw_score(outputs)
        return self._normalize_score(raw_score)
