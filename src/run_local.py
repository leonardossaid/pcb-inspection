"""Local PCB inspection runner: aligns samples, scores ROIs, stores evidences & SQLite logs."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alignment import TemplateAligner
from src.config import InspectionStatus, LocalInspectionConfig
from src.roi import classify_score, extract_rois
from src.scorer import AnomalyScorer, HeuristicAnomalyScorer, OnnxAnomalyScorer
from src.storage_local import LocalInspectionStorage, RoiInspectionResult

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
STATUS_PRIORITY: dict[InspectionStatus, int] = {"PASS": 0, "REVIEW": 1, "FAIL": 2}


def consolidate_status(statuses: Iterable[InspectionStatus]) -> InspectionStatus:
    """Consolidate multiple ROI statuses using strict priority: FAIL > REVIEW > PASS."""
    overall: InspectionStatus = "PASS"
    for status in statuses:
        if STATUS_PRIORITY[status] > STATUS_PRIORITY[overall]:
            overall = status
    return overall


def resolve_onnx_model_path(config: LocalInspectionConfig) -> Path | None:
    """Locate configured ONNX file or discover exported `.onnx` inside `model_dir`."""
    if config.onnx_model_path.is_file():
        return config.onnx_model_path
    if config.model_dir.is_dir():
        candidates = sorted(config.model_dir.rglob("*.onnx"))
        if candidates:
            return candidates[0]
    return None


def build_scorer(config: LocalInspectionConfig) -> tuple[AnomalyScorer, str]:
    """Instantiate OnnxAnomalyScorer when an `.onnx` model exists, else HeuristicAnomalyScorer."""
    onnx_path = resolve_onnx_model_path(config)
    if onnx_path is not None:
        print(f"[scorer] Using OnnxAnomalyScorer ({onnx_path})")
        return OnnxAnomalyScorer(onnx_path), "onnx"

    print("[scorer] No ONNX model found; falling back to HeuristicAnomalyScorer")
    return HeuristicAnomalyScorer(), "heuristic"


def generate_demo_samples(golden_bgr: np.ndarray, samples_dir: Path) -> list[Path]:
    """Generate synthetic OK, REVIEW, and FAIL sample boards derived from golden_pcb.png."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    h, w = golden_bgr.shape[:2]
    created: list[Path] = []

    # 1. Board OK (slight camera shift, no component defect)
    shift_matrix = np.float32([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0]])
    ok_img = cv2.warpAffine(golden_bgr, shift_matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    ok_path = samples_dir / "PCB_DEMO_001_OK.png"
    cv2.imwrite(str(ok_path), ok_img)
    created.append(ok_path)

    # 2. Board REVIEW (moderate anomaly on C12 capacitor bank -> score in [0.35, 0.65))
    review_img = golden_bgr.copy()
    cv2.rectangle(review_img, (545, 145), (636, 225), (235, 240, 245), -1)
    for lx in range(552, 632, 16):
        cv2.line(review_img, (lx, 147), (lx, 223), (20, 20, 220), 2)
    review_path = samples_dir / "PCB_DEMO_002_REVIEW.png"
    cv2.imwrite(str(review_path), review_img)
    created.append(review_path)

    # 3. Board FAIL (severe defect / burn mark across U1 MCU)
    fail_img = golden_bgr.copy()
    cv2.rectangle(fail_img, (285, 195), (455, 365), (245, 245, 250), -1)
    cv2.line(fail_img, (285, 195), (455, 365), (10, 10, 230), 8)
    fail_path = samples_dir / "PCB_DEMO_003_FAIL.png"
    cv2.imwrite(str(fail_path), fail_img)
    created.append(fail_path)

    return created


def run_inspection_pipeline(config: LocalInspectionConfig | None = None) -> list[dict[str, Any]]:
    """Run local inspection over all images in `config.samples_dir`."""
    cfg = config or LocalInspectionConfig()

    golden_bgr = cv2.imread(str(cfg.golden_image_path), cv2.IMREAD_COLOR)
    if golden_bgr is None:
        raise FileNotFoundError(
            f"Golden reference PCB image not found or unreadable: {cfg.golden_image_path}"
        )

    aligner = TemplateAligner(golden_bgr)
    golden_rois = extract_rois(golden_bgr, cfg.rois)
    scorer, scorer_type = build_scorer(cfg)
    storage = LocalInspectionStorage(
        db_path=cfg.sqlite_db_path,
        evidences_dir=cfg.evidences_dir,
    )

    if not cfg.samples_dir.is_dir():
        print(f"[run_local] Samples directory does not exist: {cfg.samples_dir}")
        return []

    sample_files = sorted(
        path
        for path in cfg.samples_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    if not sample_files:
        print(
            f"[run_local] No sample images found in {cfg.samples_dir}. "
            "Place PCB images there or pass --generate-demo-samples."
        )
        return []

    results_summary: list[dict[str, Any]] = []
    for sample_path in sample_files:
        board_serial = sample_path.stem
        sample_bgr = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
        if sample_bgr is None:
            print(f"[run_local] Skipping unreadable image: {sample_path}")
            continue

        aligned_bgr, aligned_ok = aligner.align(sample_bgr)
        roi_crops = extract_rois(aligned_bgr, cfg.rois)

        roi_results: list[RoiInspectionResult] = []
        for roi_spec in cfg.rois:
            crop = roi_crops[roi_spec.name]
            ref_crop = golden_rois[roi_spec.name]
            score = scorer.score(crop, reference_bgr=ref_crop)
            status = classify_score(score, roi_spec)

            evidence_path: str | None = None
            if status in ("REVIEW", "FAIL"):
                saved = storage.save_evidence(
                    board_serial=board_serial,
                    roi_name=roi_spec.name,
                    roi_bgr=crop,
                    status=status,
                )
                evidence_path = str(saved)

            roi_results.append(
                RoiInspectionResult(
                    roi_name=roi_spec.name,
                    score=round(float(score), 6),
                    status=status,
                    evidence_path=evidence_path,
                )
            )

        overall_status = consolidate_status(r.status for r in roi_results)
        inspection_id = storage.save_inspection(
            board_serial=board_serial,
            image_path=sample_path,
            aligned_ok=aligned_ok,
            overall_status=overall_status,
            roi_results=roi_results,
            scorer_type=scorer_type,
        )

        record_summary = {
            "inspection_id": inspection_id,
            "board_serial": board_serial,
            "aligned_ok": aligned_ok,
            "overall_status": overall_status,
            "scorer_type": scorer_type,
            "roi_results": [r.model_dump() for r in roi_results],
        }
        results_summary.append(record_summary)

        roi_brief = ", ".join(f"{r.roi_name}:{r.status}({r.score:.3f})" for r in roi_results)
        print(
            f"[board={board_serial}] id={inspection_id} aligned={aligned_ok} "
            f"overall={overall_status} | {roi_brief}"
        )

    return results_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run local PCB visual inspection pipeline against golden_pcb.png."
    )
    parser.add_argument("--golden", type=Path, default=None, help="Path to golden reference image")
    parser.add_argument("--samples-dir", type=Path, default=None, help="Directory with PCB samples")
    parser.add_argument("--onnx-model", type=Path, default=None, help="Explicit path to .onnx model")
    parser.add_argument("--db-path", type=Path, default=None, help="Path to SQLite database file")
    parser.add_argument(
        "--evidences-dir",
        type=Path,
        default=None,
        help="Output folder for REVIEW/FAIL evidence crops",
    )
    parser.add_argument(
        "--generate-demo-samples",
        action="store_true",
        help="Create 3 synthetic demo PCB images in samples-dir before running inspection",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    defaults = LocalInspectionConfig()

    config = LocalInspectionConfig(
        golden_image_path=args.golden or defaults.golden_image_path,
        samples_dir=args.samples_dir or defaults.samples_dir,
        onnx_model_path=args.onnx_model or defaults.onnx_model_path,
        sqlite_db_path=args.db_path or defaults.sqlite_db_path,
        evidences_dir=args.evidences_dir or defaults.evidences_dir,
    )

    if args.generate_demo_samples:
        golden_bgr = cv2.imread(str(config.golden_image_path), cv2.IMREAD_COLOR)
        if golden_bgr is None:
            raise FileNotFoundError(f"Golden image not found: {config.golden_image_path}")
        created = generate_demo_samples(golden_bgr, config.samples_dir)
        print(f"[demo] Generated {len(created)} demo samples in {config.samples_dir}")

    run_inspection_pipeline(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
