"""Unit tests for the AWS S3 + DynamoDB storage adapter and Lambda S3 event handler."""

from __future__ import annotations

import io
from decimal import Decimal
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.config import AwsInspectionConfig, RoiSpec
from src.lambda_handler import AwsInspectionRuntime, handler
from src.storage_aws import AwsInspectionStorage
from tests.test_pipeline import _make_synthetic_pcb


class _InMemoryS3Client:
    """Lightweight in-memory S3 fake for offline unit testing."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(
        self,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
    ) -> dict[str, Any]:
        del ContentType
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": "fake-etag"}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise KeyError(f"Missing S3 object s3://{Bucket}/{Key}")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


class _InMemoryDynamoTable:
    """Lightweight in-memory DynamoDB Table fake enforcing no raw Python floats."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str], dict[str, Any]] = {}

    @classmethod
    def _assert_no_floats(cls, value: Any) -> None:
        if isinstance(value, float):
            raise TypeError("DynamoDB does not accept native float; must convert to Decimal.")
        if isinstance(value, dict):
            for v in value.values():
                cls._assert_no_floats(v)
        elif isinstance(value, list):
            for v in value:
                cls._assert_no_floats(v)

    def put_item(self, Item: dict[str, Any]) -> dict[str, Any]:
        self._assert_no_floats(Item)
        key = (str(Item["board_serial"]), str(Item["inspection_id"]))
        self.items[key] = Item
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}

    def get_item(self, Key: dict[str, str]) -> dict[str, Any]:
        key = (Key["board_serial"], Key["inspection_id"])
        if key not in self.items:
            return {}
        return {"Item": self.items[key]}


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def test_aws_inspection_storage_uploads_s3_evidence_and_dynamodb_decimal_item() -> None:
    s3 = _InMemoryS3Client()
    ddb = _InMemoryDynamoTable()
    storage = AwsInspectionStorage(
        evidences_bucket="pcb-evidences-prod",
        dynamodb_table_name="pcb-inspections-prod",
        evidences_prefix="evidences",
        s3_client=s3,
        dynamodb_table=ddb,
    )

    crop = np.full((48, 64, 3), (30, 50, 220), dtype=np.uint8)
    s3_uri = storage.save_evidence("SN-AWS-01", "u1_mcu", crop, status="FAIL")

    assert s3_uri == "s3://pcb-evidences-prod/evidences/SN-AWS-01/u1_mcu_fail.png"
    raw_png = s3.objects[("pcb-evidences-prod", "evidences/SN-AWS-01/u1_mcu_fail.png")]
    decoded = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (48, 64, 3)

    inspection_id = storage.save_inspection(
        board_serial="SN-AWS-01",
        image_path="s3://pcb-incoming/samples/SN-AWS-01.png",
        aligned_ok=True,
        overall_status="FAIL",
        roi_results=[
            {
                "roi_name": "u1_mcu",
                "score": 0.91,
                "status": "FAIL",
                "evidence_path": s3_uri,
            }
        ],
        scorer_type="onnx",
    )

    stored_raw = ddb.items[("SN-AWS-01", inspection_id)]
    assert isinstance(stored_raw["max_score"], Decimal)

    fetched = storage.get_inspection("SN-AWS-01", inspection_id)
    assert fetched is not None
    assert fetched["overall_status"] == "FAIL"
    assert fetched["max_score"] == pytest.approx(0.91)
    assert fetched["roi_results"][0]["evidence_path"] == s3_uri


def test_lambda_handler_processes_s3_object_created_event(tmp_path: Path) -> None:
    s3 = _InMemoryS3Client()
    ddb = _InMemoryDynamoTable()

    golden = _make_synthetic_pcb(640, 480)
    defective = golden.copy()
    cv2.rectangle(defective, (215, 145), (365, 295), (255, 255, 255), -1)

    s3.put_object("pcb-assets", "reference/golden_pcb.png", _encode_png(golden))
    s3.put_object("pcb-incoming", "line-1/PCB_LOT9_0042.png", _encode_png(defective))

    aws_cfg = AwsInspectionConfig(
        assets_bucket="pcb-assets",
        golden_s3_key="reference/golden_pcb.png",
        onnx_model_s3_key="models/patchcore/missing.onnx",
        evidences_bucket="pcb-evidences",
        evidences_prefix="evidences",
        dynamodb_table_name="pcb-inspections",
        local_cache_dir=tmp_path / "lambda_cache",
        rois=[
            RoiSpec(
                name="u1",
                x=210,
                y=140,
                width=160,
                height=160,
                review_threshold=0.30,
                fail_threshold=0.60,
            )
        ],
    )

    runtime = AwsInspectionRuntime(config=aws_cfg, s3_client=s3, dynamodb_table=ddb)
    s3_event = {
        "Records": [
            {
                "s3": {
                    "bucket": {"name": "pcb-incoming"},
                    "object": {"key": "line-1/PCB_LOT9_0042.png"},
                }
            }
        ]
    }

    response = handler(s3_event, context=None, runtime=runtime)

    assert response["statusCode"] == 200
    assert response["processed"] == 1
    result = response["inspections"][0]
    assert result["board_serial"] == "PCB_LOT9_0042"
    assert result["overall_status"] == "FAIL"
    assert (
        "pcb-evidences",
        "evidences/PCB_LOT9_0042/u1_fail.png",
    ) in s3.objects


def test_aws_config_from_env_supports_custom_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localstack:4566")
    monkeypatch.setenv("PCB_DYNAMODB_TABLE", "custom-pcb-table")

    cfg = AwsInspectionConfig.from_env()
    assert cfg.endpoint_url == "http://localstack:4566"
    assert cfg.dynamodb_table_name == "custom-pcb-table"

