"""AWS persistence adapter: S3 for evidence crops and DynamoDB for inspection records."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from src.config import InspectionStatus
from src.storage_local import RoiInspectionResult, _sanitize_token


def _to_dynamodb_compatible(value: Any) -> Any:
    """Recursively convert floats into Decimal instances required by DynamoDB."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return Decimal(str(round(value, 6)))
    if isinstance(value, dict):
        return {k: _to_dynamodb_compatible(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_dynamodb_compatible(v) for v in value]
    return value


def _from_dynamodb_compatible(value: Any) -> Any:
    """Recursively convert DynamoDB Decimal values back to native Python int/float."""
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, dict):
        return {k: _from_dynamodb_compatible(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_dynamodb_compatible(v) for v in value]
    return value


class AwsInspectionStorage:
    """Drop-in cloud counterpart to `LocalInspectionStorage` backed by S3 and DynamoDB."""

    def __init__(
        self,
        evidences_bucket: str,
        dynamodb_table_name: str,
        evidences_prefix: str = "evidences",
        region_name: str = "us-east-1",
        endpoint_url: str | None = None,
        s3_client: Any | None = None,
        dynamodb_table: Any | None = None,
    ) -> None:
        self.evidences_bucket = evidences_bucket
        self.evidences_prefix = evidences_prefix.strip("/")
        self.dynamodb_table_name = dynamodb_table_name
        self.region_name = region_name
        self.endpoint_url = endpoint_url

        if s3_client is None or dynamodb_table is None:
            try:
                import boto3
                from botocore.config import Config as BotocoreConfig
            except ImportError as exc:
                raise RuntimeError(
                    'AWS dependencies (`boto3`) are not installed. Install with: pip install -e ".[aws]"'
                ) from exc

            if s3_client is None:
                s3_cfg = (
                    BotocoreConfig(s3={"addressing_style": "path"})
                    if endpoint_url is not None
                    else None
                )
                s3_client = boto3.client(
                    "s3",
                    region_name=region_name,
                    endpoint_url=endpoint_url,
                    config=s3_cfg,
                )
            if dynamodb_table is None:
                dynamodb_res = boto3.resource(
                    "dynamodb",
                    region_name=region_name,
                    endpoint_url=endpoint_url,
                )
                dynamodb_table = dynamodb_res.Table(dynamodb_table_name)

        self.s3_client = s3_client
        self.dynamodb_table = dynamodb_table

    def save_evidence(
        self,
        board_serial: str,
        roi_name: str,
        roi_bgr: np.ndarray,
        status: str | None = None,
    ) -> str:
        """Encode ROI crop as PNG in memory and upload to `s3://<bucket>/<prefix>/<board_serial>/`."""
        if not isinstance(roi_bgr, np.ndarray) or roi_bgr.size == 0:
            raise ValueError("roi_bgr must be a non-empty numpy array.")

        ok, encoded = cv2.imencode(".png", roi_bgr)
        if not ok:
            raise ValueError("Failed to encode ROI evidence image as PNG.")

        safe_serial = _sanitize_token(board_serial)
        safe_roi = _sanitize_token(roi_name)
        filename = (
            f"{safe_roi}_{_sanitize_token(status.lower())}.png"
            if status
            else f"{safe_roi}.png"
        )
        prefix_part = f"{self.evidences_prefix}/" if self.evidences_prefix else ""
        s3_key = f"{prefix_part}{safe_serial}/{filename}"

        self.s3_client.put_object(
            Bucket=self.evidences_bucket,
            Key=s3_key,
            Body=encoded.tobytes(),
            ContentType="image/png",
        )
        return f"s3://{self.evidences_bucket}/{s3_key}"

    def save_inspection(
        self,
        board_serial: str,
        image_path: str | Path,
        aligned_ok: bool,
        overall_status: InspectionStatus,
        roi_results: Sequence[RoiInspectionResult | dict[str, Any]],
        scorer_type: str = "onnx",
    ) -> str:
        """Write inspection item to DynamoDB (partition key `board_serial`, sort key `inspection_id`)."""
        if overall_status not in ("PASS", "REVIEW", "FAIL"):
            raise ValueError(f"Invalid overall_status: {overall_status}")

        serialized_rois: list[dict[str, Any]] = []
        for item in roi_results:
            if isinstance(item, RoiInspectionResult):
                serialized_rois.append(item.model_dump())
            else:
                serialized_rois.append(RoiInspectionResult.model_validate(item).model_dump())

        max_score = max((float(r["score"]) for r in serialized_rois), default=0.0)
        created_at = datetime.now(timezone.utc).isoformat()
        inspection_id = f"{created_at}#{uuid4().hex[:8]}"

        raw_item: dict[str, Any] = {
            "board_serial": board_serial,
            "inspection_id": inspection_id,
            "image_path": str(image_path),
            "aligned_ok": bool(aligned_ok),
            "overall_status": overall_status,
            "max_score": max_score,
            "scorer_type": scorer_type,
            "roi_results": serialized_rois,
            "created_at": created_at,
        }
        self.dynamodb_table.put_item(Item=_to_dynamodb_compatible(raw_item))
        return inspection_id

    def get_inspection(self, board_serial: str, inspection_id: str) -> dict[str, Any] | None:
        """Retrieve a single inspection record by `(board_serial, inspection_id)`."""
        response = self.dynamodb_table.get_item(
            Key={"board_serial": board_serial, "inspection_id": inspection_id}
        )
        item = response.get("Item")
        return _from_dynamodb_compatible(item) if item is not None else None
