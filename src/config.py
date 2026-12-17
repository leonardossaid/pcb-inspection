"""Configuration schemas for local-first PCB inspection."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import gettempdir
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

InspectionStatus = Literal["PASS", "REVIEW", "FAIL"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RoiSpec(BaseModel):
    """Region of Interest (ROI) specification in golden reference coordinates."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, description="Unique identifier for the component/region")
    x: int = Field(..., ge=0, description="Top-left X coordinate in pixels")
    y: int = Field(..., ge=0, description="Top-left Y coordinate in pixels")
    width: int = Field(..., gt=0, description="Width of the ROI in pixels")
    height: int = Field(..., gt=0, description="Height of the ROI in pixels")
    review_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Minimum anomaly score [0, 1] to flag as REVIEW",
    )
    fail_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Minimum anomaly score [0, 1] to flag as FAIL",
    )

    @model_validator(mode="after")
    def _validate_thresholds(self) -> RoiSpec:
        if self.fail_threshold < self.review_threshold:
            raise ValueError(
                f"fail_threshold ({self.fail_threshold}) must be >= review_threshold ({self.review_threshold})"
            )
        return self


def default_rois() -> list[RoiSpec]:
    """Default set of PCB ROIs calibrated for an 800x600 golden PCB template."""
    return [
        RoiSpec(
            name="u1_mcu",
            x=280,
            y=190,
            width=180,
            height=180,
            review_threshold=0.30,
            fail_threshold=0.60,
        ),
        RoiSpec(
            name="j1_connector",
            x=50,
            y=140,
            width=110,
            height=280,
            review_threshold=0.35,
            fail_threshold=0.65,
        ),
        RoiSpec(
            name="c12_capacitor_bank",
            x=530,
            y=120,
            width=190,
            height=140,
            review_threshold=0.35,
            fail_threshold=0.65,
        ),
        RoiSpec(
            name="r5_resistor_array",
            x=530,
            y=320,
            width=190,
            height=150,
            review_threshold=0.35,
            fail_threshold=0.65,
        ),
    ]


class LocalInspectionConfig(BaseModel):
    """Local filesystem and database configuration.

    Designed with clear boundaries so local paths and SQLite can be swapped
    for S3 prefixes and DynamoDB/RDS in an AWS deployment without changing core logic.
    """

    base_dir: Path = Field(default=PROJECT_ROOT)
    golden_image_path: Path = Field(default=PROJECT_ROOT / "data" / "golden_pcb.png")
    raw_dataset_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw_dataset")
    samples_dir: Path = Field(default=PROJECT_ROOT / "data" / "samples")
    dataset_dir: Path = Field(default=PROJECT_ROOT / "data" / "dataset")
    outputs_dir: Path = Field(default=PROJECT_ROOT / "outputs")
    evidences_dir: Path = Field(default=PROJECT_ROOT / "outputs" / "evidences")
    model_dir: Path = Field(default=PROJECT_ROOT / "outputs" / "model")
    onnx_model_path: Path = Field(default=PROJECT_ROOT / "outputs" / "model" / "model.onnx")
    sqlite_db_path: Path = Field(default=PROJECT_ROOT / "outputs" / "inspections.db")
    rois: list[RoiSpec] = Field(default_factory=default_rois)


class AwsInspectionConfig(BaseModel):
    """AWS deployment configuration (S3 + DynamoDB + Lambda/ECS cache)."""

    region_name: str = Field(default="us-east-1")
    endpoint_url: str | None = Field(
        default=None,
        description="Optional custom AWS endpoint URL (e.g. http://localhost:4566 for LocalStack)",
    )
    assets_bucket: str = Field(default="pcb-inspection-assets")
    golden_s3_key: str = Field(default="reference/golden_pcb.png")
    onnx_model_s3_key: str = Field(default="models/patchcore/model.onnx")
    evidences_bucket: str = Field(default="pcb-inspection-evidences")
    evidences_prefix: str = Field(default="evidences")
    dynamodb_table_name: str = Field(default="pcb-inspections")
    local_cache_dir: Path = Field(default=Path(gettempdir()) / "pcb-inspection-cache")
    rois: list[RoiSpec] = Field(default_factory=default_rois)

    @classmethod
    def from_env(cls) -> AwsInspectionConfig:
        """Build AWS configuration from environment variables (e.g. inside AWS Lambda/ECS)."""
        defaults = cls()
        raw_endpoint = os.getenv("AWS_ENDPOINT_URL", "").strip()
        return cls(
            region_name=os.getenv("AWS_REGION", defaults.region_name),
            endpoint_url=raw_endpoint or None,
            assets_bucket=os.getenv("PCB_ASSETS_BUCKET", defaults.assets_bucket),
            golden_s3_key=os.getenv("PCB_GOLDEN_S3_KEY", defaults.golden_s3_key),
            onnx_model_s3_key=os.getenv("PCB_ONNX_S3_KEY", defaults.onnx_model_s3_key),
            evidences_bucket=os.getenv("PCB_EVIDENCES_BUCKET", defaults.evidences_bucket),
            evidences_prefix=os.getenv("PCB_EVIDENCES_PREFIX", defaults.evidences_prefix),
            dynamodb_table_name=os.getenv("PCB_DYNAMODB_TABLE", defaults.dynamodb_table_name),
            local_cache_dir=Path(os.getenv("PCB_CACHE_DIR", str(defaults.local_cache_dir))),
        )

