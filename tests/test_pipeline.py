"""Unit and integration tests for the local-first PCB inspection pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.prepare_dataset import parse_txt_boxes, parse_xml_boxes, prepare_dataset
from src.alignment import TemplateAligner
from src.config import LocalInspectionConfig, RoiSpec
from src.roi import classify_score, extract_rois
from src.run_local import consolidate_status, run_inspection_pipeline
from src.scorer import IMAGENET_MEAN, IMAGENET_STD, HeuristicAnomalyScorer, OnnxAnomalyScorer
from src.storage_local import LocalInspectionStorage, RoiInspectionResult


def _make_synthetic_pcb(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a deterministic, feature-rich synthetic PCB image for ORB matching tests."""
    rng = np.random.default_rng(12345)
    board = np.full((height, width, 3), (35, 95, 25), dtype=np.uint8)
    noise = rng.integers(-12, 13, size=(height, width, 3), dtype=np.int16)
    board = np.clip(board.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Corner fiducials and asymmetric component layout
    for cx, cy in [(45, 45), (width - 45, 45), (45, height - 45), (width - 45, height - 45)]:
        cv2.circle(board, (cx, cy), 16, (220, 220, 220), 2)
        cv2.circle(board, (cx, cy), 6, (60, 200, 240), -1)

    # MCU package + pins
    cv2.rectangle(board, (220, 150), (360, 290), (25, 25, 30), -1)
    for pin in range(160, 285, 14):
        cv2.rectangle(board, (202, pin), (220, pin + 6), (200, 205, 210), -1)
        cv2.rectangle(board, (360, pin), (378, pin + 6), (200, 205, 210), -1)

    # Asymmetric passive bank & silkscreen text
    for idx, x in enumerate(range(430, 580, 35)):
        cv2.rectangle(board, (x, 110 + idx * 12), (x + 20, 175 + idx * 12), (80, 140, 200), -1)
        cv2.rectangle(board, (x, 100 + idx * 12), (x + 20, 110 + idx * 12), (210, 210, 210), -1)

    for y in range(80, 410, 34):
        cv2.line(board, (70, y), (200, y + 10), (70, 160, 85), 2)

    cv2.putText(board, "PCB-REV-A1", (80, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2)
    cv2.putText(board, "U1-STM32", (238, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
    return board


# ---------------------------------------------------------------------------
# 1. extract_rois tests
# ---------------------------------------------------------------------------


def test_extract_rois_standard_crops() -> None:
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[20:70, 40:120] = (10, 20, 250)
    image[100:160, 150:250] = (200, 100, 50)

    rois = [
        RoiSpec(name="u1", x=40, y=20, width=80, height=50),
        RoiSpec(name="c1", x=150, y=100, width=100, height=60),
    ]

    crops = extract_rois(image, rois)

    assert set(crops.keys()) == {"u1", "c1"}
    assert crops["u1"].shape == (50, 80, 3)
    assert crops["c1"].shape == (60, 100, 3)
    assert np.all(crops["u1"] == (10, 20, 250))

    # Ensure returned crop is an independent copy
    crops["u1"][:] = 0
    assert np.all(image[20:70, 40:120] == (10, 20, 250))


def test_extract_rois_clamps_safely_at_image_borders() -> None:
    image = np.ones((100, 120, 3), dtype=np.uint8) * 128
    overflow_roi = RoiSpec(name="edge_connector", x=95, y=80, width=60, height=50)

    crops = extract_rois(image, [overflow_roi])

    # Clamped width = 120 - 95 = 25; clamped height = 100 - 80 = 20
    assert crops["edge_connector"].shape == (20, 25, 3)


def test_extract_rois_validates_empty_and_out_of_bounds() -> None:
    roi = RoiSpec(name="outside", x=400, y=300, width=50, height=50)
    valid_img = np.zeros((200, 200, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="outside image bounds"):
        extract_rois(valid_img, [roi])

    with pytest.raises(ValueError, match="cannot be empty"):
        extract_rois(np.zeros((0, 0, 3), dtype=np.uint8), [roi])

    dup = RoiSpec(name="dup", x=10, y=10, width=20, height=20)
    with pytest.raises(ValueError, match="Duplicate ROI name"):
        extract_rois(valid_img, [dup, dup])


# ---------------------------------------------------------------------------
# 2. classify_score tests
# ---------------------------------------------------------------------------


def test_classify_score_pass_review_fail_and_boundaries() -> None:
    roi = RoiSpec(
        name="u1_mcu",
        x=10,
        y=10,
        width=50,
        height=50,
        review_threshold=0.35,
        fail_threshold=0.70,
    )

    assert classify_score(0.0, roi) == "PASS"
    assert classify_score(0.3499, roi) == "PASS"
    assert classify_score(0.35, roi) == "REVIEW"
    assert classify_score(0.6999, roi) == "REVIEW"
    assert classify_score(0.70, roi) == "FAIL"
    assert classify_score(1.0, roi) == "FAIL"

    with pytest.raises(ValueError, match="NaN"):
        classify_score(float("nan"), roi)


# ---------------------------------------------------------------------------
# 3. TemplateAligner tests
# ---------------------------------------------------------------------------


def test_template_aligner_recovers_transformed_pcb() -> None:
    golden = _make_synthetic_pcb(width=640, height=480)
    aligner = TemplateAligner(golden)

    # Apply camera rotation (4 degrees) + translation (+14px, -10px)
    center = (320.0, 240.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle=4.0, scale=0.98)
    rot_mat[0, 2] += 14.0
    rot_mat[1, 2] -= 10.0
    warped = cv2.warpAffine(
        golden,
        rot_mat,
        (640, 480),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )

    aligned_bgr, aligned_ok = aligner.align(warped)

    assert aligned_ok is True
    assert aligned_bgr.shape == golden.shape

    # Compare interior region away from black warp borders
    interior_golden = golden[70:410, 90:550].astype(np.float32)
    interior_warped = warped[70:410, 90:550].astype(np.float32)
    interior_aligned = aligned_bgr[70:410, 90:550].astype(np.float32)

    before_error = float(np.mean(np.abs(interior_golden - interior_warped)))
    after_error = float(np.mean(np.abs(interior_golden - interior_aligned)))
    assert after_error < before_error
    assert after_error < 18.0


def test_template_aligner_handles_featureless_image_gracefully() -> None:
    golden = _make_synthetic_pcb(width=640, height=480)
    aligner = TemplateAligner(golden)

    blank = np.zeros((300, 400, 3), dtype=np.uint8)
    aligned_bgr, aligned_ok = aligner.align(blank)

    assert aligned_ok is False
    assert aligned_bgr.shape == golden.shape


# ---------------------------------------------------------------------------
# 4. LocalInspectionStorage tests
# ---------------------------------------------------------------------------


def test_local_inspection_storage_sqlite_and_evidences(tmp_path: Path) -> None:
    db_path = tmp_path / "outputs" / "inspections.db"
    evidences_dir = tmp_path / "outputs" / "evidences"
    storage = LocalInspectionStorage(db_path=db_path, evidences_dir=evidences_dir)

    crop = np.full((64, 64, 3), (0, 0, 255), dtype=np.uint8)
    evidence_file = storage.save_evidence(
        board_serial="PCB-SN-1001",
        roi_name="u1_mcu",
        roi_bgr=crop,
        status="FAIL",
    )

    assert evidence_file.is_file()
    assert evidence_file.parent == evidences_dir / "PCB-SN-1001"
    loaded_crop = cv2.imread(str(evidence_file), cv2.IMREAD_COLOR)
    assert loaded_crop is not None
    assert loaded_crop.shape == (64, 64, 3)

    roi_results = [
        RoiInspectionResult(
            roi_name="u1_mcu",
            score=0.88,
            status="FAIL",
            evidence_path=str(evidence_file),
        ),
        RoiInspectionResult(
            roi_name="j1_connector",
            score=0.12,
            status="PASS",
            evidence_path=None,
        ),
    ]

    row_id = storage.save_inspection(
        board_serial="PCB-SN-1001",
        image_path=tmp_path / "samples" / "PCB-SN-1001.png",
        aligned_ok=True,
        overall_status="FAIL",
        roi_results=roi_results,
        scorer_type="heuristic",
    )

    assert row_id >= 1
    fetched = storage.get_inspection(row_id)
    assert fetched is not None
    assert fetched["board_serial"] == "PCB-SN-1001"
    assert fetched["aligned_ok"] is True
    assert fetched["overall_status"] == "FAIL"
    assert pytest.approx(fetched["max_score"], rel=1e-5) == 0.88
    assert len(fetched["roi_results"]) == 2
    assert fetched["roi_results"][0]["status"] == "FAIL"

    listed = storage.list_inspections(board_serial="PCB-SN-1001")
    assert len(listed) == 1
    assert listed[0]["id"] == row_id


# ---------------------------------------------------------------------------
# 5. Scorer, consolidation, end-to-end run_local, and prepare_dataset tests
# ---------------------------------------------------------------------------


def test_heuristic_scorer_and_status_consolidation() -> None:
    scorer = HeuristicAnomalyScorer()
    golden_crop = _make_synthetic_pcb(200, 200)
    defective_crop = golden_crop.copy()
    cv2.rectangle(defective_crop, (20, 20), (180, 180), (250, 250, 250), -1)

    ok_score = scorer.score(golden_crop, reference_bgr=golden_crop)
    bad_score = scorer.score(defective_crop, reference_bgr=golden_crop)

    assert ok_score == pytest.approx(0.0, abs=1e-6)
    assert 0.5 < bad_score <= 1.0
    assert IMAGENET_MEAN.shape == (3,)
    assert IMAGENET_STD.shape == (3,)

    assert consolidate_status(["PASS", "PASS"]) == "PASS"
    assert consolidate_status(["PASS", "REVIEW", "PASS"]) == "REVIEW"
    assert consolidate_status(["PASS", "REVIEW", "FAIL"]) == "FAIL"


def test_onnx_anomaly_scorer_preprocessing_and_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeMeta:
        def __init__(self, name: str, shape: list[int]) -> None:
            self.name = name
            self.shape = shape

    class _FakeSession:
        def __init__(self, path: str, providers: list[str]) -> None:
            assert providers == ["CPUExecutionProvider"]
            self.path = path

        def get_inputs(self) -> list[_FakeMeta]:
            return [_FakeMeta("input", [1, 3, 256, 256])]

        def get_outputs(self) -> list[_FakeMeta]:
            return [_FakeMeta("pred_score", [1])]

        def run(self, _out_names: None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            tensor = feed["input"]
            assert tensor.shape == (1, 3, 256, 256)
            assert tensor.dtype == np.float32
            return [np.array([0.72], dtype=np.float32)]

    dummy_onnx = tmp_path / "model.onnx"
    dummy_onnx.write_bytes(b"fake-onnx")
    monkeypatch.setattr("src.scorer.ort.InferenceSession", _FakeSession)

    scorer = OnnxAnomalyScorer(dummy_onnx)
    # Pure white image (255, 255, 255) -> scaled RGB = 1.0 -> (1.0 - mean) / std
    white_bgr = np.full((80, 120, 3), 255, dtype=np.uint8)
    nchw = scorer.preprocess(white_bgr)

    assert nchw.shape == (1, 3, 256, 256)
    assert nchw.dtype == np.float32
    expected_channels = (1.0 - IMAGENET_MEAN) / IMAGENET_STD
    for ch in range(3):
        assert np.allclose(nchw[0, ch], expected_channels[ch], atol=1e-5)

    pred = scorer.score(white_bgr)
    assert pred == pytest.approx(0.72, rel=1e-5)
    assert 0.0 <= pred <= 1.0


def test_run_inspection_pipeline_end_to_end(tmp_path: Path) -> None:
    golden = _make_synthetic_pcb(640, 480)
    golden_path = tmp_path / "golden_pcb.png"
    cv2.imwrite(str(golden_path), golden)

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()

    # Sample 1: clean board -> PASS
    cv2.imwrite(str(samples_dir / "SN_OK.png"), golden)

    # Sample 2: severe defect inside u1 ROI -> FAIL + saved evidence
    fail_board = golden.copy()
    cv2.rectangle(fail_board, (215, 145), (365, 295), (255, 255, 255), -1)
    cv2.imwrite(str(samples_dir / "SN_FAIL.png"), fail_board)

    cfg = LocalInspectionConfig(
        base_dir=tmp_path,
        golden_image_path=golden_path,
        samples_dir=samples_dir,
        evidences_dir=tmp_path / "evidences",
        model_dir=tmp_path / "model",
        onnx_model_path=tmp_path / "model" / "model.onnx",
        sqlite_db_path=tmp_path / "outputs" / "inspections.db",
        rois=[
            RoiSpec(
                name="u1",
                x=210,
                y=140,
                width=160,
                height=160,
                review_threshold=0.30,
                fail_threshold=0.60,
            ),
            RoiSpec(
                name="passives",
                x=425,
                y=95,
                width=165,
                height=130,
                review_threshold=0.30,
                fail_threshold=0.60,
            ),
        ],
    )

    summaries = run_inspection_pipeline(cfg)
    by_serial = {item["board_serial"]: item for item in summaries}

    assert by_serial["SN_OK"]["overall_status"] == "PASS"
    assert by_serial["SN_FAIL"]["overall_status"] == "FAIL"
    assert not (cfg.evidences_dir / "SN_OK").exists()
    assert (cfg.evidences_dir / "SN_FAIL" / "u1_fail.png").is_file()


def test_prepare_dataset_supports_txt_and_xml(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_dataset"
    out_dir = tmp_path / "dataset"
    raw_dir.mkdir()

    board = _make_synthetic_pcb(512, 512)
    cv2.imwrite(str(raw_dir / "board_txt.png"), board)
    (raw_dir / "board_txt.txt").write_text("40 50 140 150 1\n", encoding="utf-8")

    cv2.imwrite(str(raw_dir / "board_xml.png"), board)
    (raw_dir / "board_xml.xml").write_text(
        """<annotation>
            <object>
                <name>missing_hole</name>
                <bndbox>
                    <xmin>300</xmin>
                    <ymin>310</ymin>
                    <xmax>390</xmax>
                    <ymax>400</ymax>
                </bndbox>
            </object>
        </annotation>""",
        encoding="utf-8",
    )

    assert parse_txt_boxes(raw_dir / "board_txt.txt") == [(40, 50, 140, 150)]
    assert parse_xml_boxes(raw_dir / "board_xml.xml") == [(300, 310, 390, 400)]

    stats = prepare_dataset(raw_dir=raw_dir, output_dir=out_dir, patch_size=256)
    assert stats["images_processed"] == 2
    assert stats["good_patches"] >= 2
    assert stats["bad_patches"] >= 2

    sample_good = next((out_dir / "good").glob("*.png"))
    sample_bad = next((out_dir / "bad").glob("*.png"))
    assert cv2.imread(str(sample_good)).shape == (256, 256, 3)
    assert cv2.imread(str(sample_bad)).shape == (256, 256, 3)
