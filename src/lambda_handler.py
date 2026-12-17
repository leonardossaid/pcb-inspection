"""AWS Lambda / container entrypoint reusing the core local-first vision pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import unquote_plus

import cv2
import numpy as np

from src.alignment import TemplateAligner
from src.config import AwsInspectionConfig
from src.roi import classify_score, extract_rois
from src.run_local import consolidate_status
from src.scorer import AnomalyScorer, HeuristicAnomalyScorer, OnnxAnomalyScorer
from src.storage_aws import AwsInspectionStorage
from src.storage_local import RoiInspectionResult


def _decode_bgr_bytes(raw_bytes: bytes, source_label: str) -> np.ndarray:
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode image bytes from {source_label}")
    return bgr


class AwsInspectionRuntime:
    """Warm-cached runtime for inspecting S3 PCB images on AWS Lambda, ECS, or Greengrass."""

    def __init__(
        self,
        config: AwsInspectionConfig,
        s3_client: Any | None = None,
        dynamodb_table: Any | None = None,
    ) -> None:
        self.config = config
        self.storage = AwsInspectionStorage(
            evidences_bucket=config.evidences_bucket,
            dynamodb_table_name=config.dynamodb_table_name,
            evidences_prefix=config.evidences_prefix,
            region_name=config.region_name,
            endpoint_url=config.endpoint_url,
            s3_client=s3_client,
            dynamodb_table=dynamodb_table,
        )
        self.s3_client = self.storage.s3_client

        config.local_cache_dir.mkdir(parents=True, exist_ok=True)
        golden_bgr = self._load_golden_image()
        self.aligner = TemplateAligner(golden_bgr)
        self.golden_rois = extract_rois(golden_bgr, config.rois)
        self.scorer, self.scorer_type = self._load_scorer()

    def _read_s3_bytes(self, bucket: str, key: str) -> bytes:
        resp = self.s3_client.get_object(Bucket=bucket, Key=key)
        body = resp["Body"]
        return body.read() if hasattr(body, "read") else bytes(body)

    def _load_golden_image(self) -> np.ndarray:
        raw = self._read_s3_bytes(self.config.assets_bucket, self.config.golden_s3_key)
        return _decode_bgr_bytes(
            raw,
            f"s3://{self.config.assets_bucket}/{self.config.golden_s3_key}",
        )

    def _load_scorer(self) -> tuple[AnomalyScorer, str]:
        cached_onnx = self.config.local_cache_dir / "model.onnx"
        if not cached_onnx.is_file():
            try:
                onnx_bytes = self._read_s3_bytes(
                    self.config.assets_bucket,
                    self.config.onnx_model_s3_key,
                )
                cached_onnx.write_bytes(onnx_bytes)
            except Exception:
                return HeuristicAnomalyScorer(), "heuristic"

        return OnnxAnomalyScorer(cached_onnx), "onnx"

    def inspect_s3_object(
        self,
        bucket: str,
        key: str,
        board_serial: str | None = None,
    ) -> dict[str, Any]:
        """Inspect a single PCB image stored at `s3://<bucket>/<key>`."""
        serial = board_serial or Path(key).stem
        image_uri = f"s3://{bucket}/{key}"
        sample_bytes = self._read_s3_bytes(bucket, key)
        sample_bgr = _decode_bgr_bytes(sample_bytes, image_uri)

        aligned_bgr, aligned_ok = self.aligner.align(sample_bgr)
        roi_crops = extract_rois(aligned_bgr, self.config.rois)

        roi_results: list[RoiInspectionResult] = []
        for roi_spec in self.config.rois:
            crop = roi_crops[roi_spec.name]
            ref_crop = self.golden_rois[roi_spec.name]
            score = self.scorer.score(crop, reference_bgr=ref_crop)
            status = classify_score(score, roi_spec)

            evidence_uri: str | None = None
            if status in ("REVIEW", "FAIL"):
                evidence_uri = self.storage.save_evidence(
                    board_serial=serial,
                    roi_name=roi_spec.name,
                    roi_bgr=crop,
                    status=status,
                )

            roi_results.append(
                RoiInspectionResult(
                    roi_name=roi_spec.name,
                    score=round(float(score), 6),
                    status=status,
                    evidence_path=evidence_uri,
                )
            )

        overall_status = consolidate_status(r.status for r in roi_results)
        inspection_id = self.storage.save_inspection(
            board_serial=serial,
            image_path=image_uri,
            aligned_ok=aligned_ok,
            overall_status=overall_status,
            roi_results=roi_results,
            scorer_type=self.scorer_type,
        )

        return {
            "inspection_id": inspection_id,
            "board_serial": serial,
            "image_uri": image_uri,
            "aligned_ok": aligned_ok,
            "overall_status": overall_status,
            "scorer_type": self.scorer_type,
            "roi_results": [r.model_dump() for r in roi_results],
        }


_RUNTIME_SINGLETON: AwsInspectionRuntime | None = None


def _get_or_init_runtime() -> AwsInspectionRuntime:
    global _RUNTIME_SINGLETON
    if _RUNTIME_SINGLETON is None:
        _RUNTIME_SINGLETON = AwsInspectionRuntime(AwsInspectionConfig.from_env())
    return _RUNTIME_SINGLETON


def _extract_targets_from_event(event: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    """Parse either an S3 ObjectCreated event or a direct `{'bucket', 'key'}` payload."""
    if "Records" in event:
        targets: list[tuple[str, str, str | None]] = []
        for record in event["Records"]:
            s3_info = record.get("s3", {})
            bucket = s3_info.get("bucket", {}).get("name")
            raw_key = s3_info.get("object", {}).get("key")
            if bucket and raw_key:
                targets.append((bucket, unquote_plus(raw_key), None))
        return targets

    if "bucket" in event and "key" in event:
        return [(str(event["bucket"]), str(event["key"]), event.get("board_serial"))]

    raise ValueError("Unsupported event format: expected S3 `Records` or `{'bucket', 'key'}`.")


def handler(
    event: dict[str, Any],
    context: Any = None,
    runtime: AwsInspectionRuntime | None = None,
) -> dict[str, Any]:
    """AWS Lambda handler processing incoming PCB images from S3."""
    del context
    active_runtime = runtime or _get_or_init_runtime()
    targets = _extract_targets_from_event(event)
    inspections = [
        active_runtime.inspect_s3_object(bucket=b, key=k, board_serial=serial)
        for b, k, serial in targets
    ]
    return {
        "statusCode": 200,
        "processed": len(inspections),
        "inspections": inspections,
    }
