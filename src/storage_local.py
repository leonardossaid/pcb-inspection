"""Local persistence adapter using SQLite and filesystem evidence crops.

Structured behind clear records and methods so migrating to AWS (DynamoDB/RDS + S3)
requires only implementing an equivalent cloud storage adapter.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from pydantic import BaseModel, Field

from src.config import InspectionStatus


class RoiInspectionResult(BaseModel):
    """Per-ROI inspection outcome serialized inside each board inspection record."""

    roi_name: str
    score: float = Field(..., ge=0.0)
    status: InspectionStatus
    evidence_path: str | None = None


class InspectionStorage(Protocol):
    """Storage boundary decoupling pipeline execution from local vs. AWS persistence."""

    def save_evidence(
        self,
        board_serial: str,
        roi_name: str,
        roi_bgr: np.ndarray,
        status: str | None = None,
    ) -> Path | str:
        """Persist ROI crop evidence (locally on disk or in S3 in AWS)."""

    def save_inspection(
        self,
        board_serial: str,
        image_path: str | Path,
        aligned_ok: bool,
        overall_status: InspectionStatus,
        roi_results: Sequence[RoiInspectionResult | dict[str, Any]],
        scorer_type: str = "heuristic",
    ) -> int | str:
        """Persist consolidated board inspection record."""


def _sanitize_token(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._") or "unknown"


class LocalInspectionStorage:
    """SQLite + local directory storage for PCB inspection records and evidence images."""

    def __init__(self, db_path: str | Path, evidences_dir: str | Path) -> None:
        self.db_path = Path(db_path)
        self.evidences_dir = Path(evidences_dir)

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.evidences_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS inspections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        board_serial TEXT NOT NULL,
                        image_path TEXT NOT NULL,
                        aligned_ok INTEGER NOT NULL,
                        overall_status TEXT NOT NULL,
                        max_score REAL NOT NULL,
                        scorer_type TEXT NOT NULL,
                        roi_results_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_inspections_board_serial
                    ON inspections (board_serial)
                    """
                )

    def save_evidence(
        self,
        board_serial: str,
        roi_name: str,
        roi_bgr: np.ndarray,
        status: str | None = None,
    ) -> Path:
        """Save an ROI evidence crop under `outputs/evidences/<board_serial>/`."""
        if not isinstance(roi_bgr, np.ndarray) or roi_bgr.size == 0:
            raise ValueError("roi_bgr must be a non-empty numpy array.")

        safe_serial = _sanitize_token(board_serial)
        safe_roi = _sanitize_token(roi_name)
        board_dir = self.evidences_dir / safe_serial
        board_dir.mkdir(parents=True, exist_ok=True)

        if status:
            filename = f"{safe_roi}_{_sanitize_token(status.lower())}.png"
        else:
            filename = f"{safe_roi}.png"

        target_path = board_dir / filename
        ok = cv2.imwrite(str(target_path), roi_bgr)
        if not ok:
            raise OSError(f"Failed to write evidence image to: {target_path}")
        return target_path

    def save_inspection(
        self,
        board_serial: str,
        image_path: str | Path,
        aligned_ok: bool,
        overall_status: InspectionStatus,
        roi_results: Sequence[RoiInspectionResult | dict[str, Any]],
        scorer_type: str = "heuristic",
    ) -> int:
        """Insert an inspection row into SQLite `inspections` table and return its row ID."""
        if overall_status not in ("PASS", "REVIEW", "FAIL"):
            raise ValueError(f"Invalid overall_status: {overall_status}")

        serialized_rois: list[dict[str, Any]] = []
        for item in roi_results:
            if isinstance(item, RoiInspectionResult):
                serialized_rois.append(item.model_dump())
            else:
                validated = RoiInspectionResult.model_validate(item)
                serialized_rois.append(validated.model_dump())

        max_score = max((float(r["score"]) for r in serialized_rois), default=0.0)
        created_at = datetime.now(timezone.utc).isoformat()
        roi_json = json.dumps(serialized_rois, ensure_ascii=False)

        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO inspections (
                        board_serial,
                        image_path,
                        aligned_ok,
                        overall_status,
                        max_score,
                        scorer_type,
                        roi_results_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        board_serial,
                        str(image_path),
                        int(bool(aligned_ok)),
                        overall_status,
                        max_score,
                        scorer_type,
                        roi_json,
                        created_at,
                    ),
                )
                return int(cursor.lastrowid)  # type: ignore[arg-type]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        record = dict(row)
        record["aligned_ok"] = bool(record["aligned_ok"])
        record["roi_results"] = json.loads(record["roi_results_json"])
        return record

    def get_inspection(self, inspection_id: int) -> dict[str, Any] | None:
        """Fetch a single inspection record by primary key ID."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM inspections WHERE id = ?",
                (inspection_id,),
            )
            row = cursor.fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_inspections(
        self,
        board_serial: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List saved inspections ordered from newest to oldest."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            if board_serial is not None:
                cursor = conn.execute(
                    "SELECT * FROM inspections WHERE board_serial = ? ORDER BY id DESC LIMIT ?",
                    (board_serial, limit),
                )
            else:
                cursor = conn.execute(
                    "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
                    (limit,),
                )
            return [self._row_to_dict(row) for row in cursor.fetchall()]
