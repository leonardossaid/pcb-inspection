"""Prepare 256x256 (or custom patch_size) good/bad ROI patches from TXT or Pascal VOC XML annotations."""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

BoundingBox = tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)


def parse_txt_boxes(txt_path: Path) -> list[BoundingBox]:
    """Parse bounding boxes from text files formatted as `x1 y1 x2 y2 ...` per line."""
    boxes: list[BoundingBox] = []
    content = txt_path.read_text(encoding="utf-8", errors="ignore")
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = [tok for tok in re.split(r"[\s,;]+", line) if tok]
        if len(tokens) < 4:
            continue
        try:
            coords = [int(round(float(tok))) for tok in tokens[:4]]
        except ValueError:
            continue

        xmin, xmax = min(coords[0], coords[2]), max(coords[0], coords[2])
        ymin, ymax = min(coords[1], coords[3]), max(coords[1], coords[3])
        if xmax > xmin and ymax > ymin:
            boxes.append((xmin, ymin, xmax, ymax))
    return boxes


def parse_xml_boxes(xml_path: Path) -> list[BoundingBox]:
    """Parse bounding boxes from Pascal VOC XML (`xmin`, `ymin`, `xmax`, `ymax`)."""
    boxes: list[BoundingBox] = []
    tree = ET.parse(xml_path)
    root = tree.getroot()

    for obj in root.findall(".//object"):
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        try:
            x1 = int(round(float(bndbox.findtext("xmin", default="0"))))
            y1 = int(round(float(bndbox.findtext("ymin", default="0"))))
            x2 = int(round(float(bndbox.findtext("xmax", default="0"))))
            y2 = int(round(float(bndbox.findtext("ymax", default="0"))))
        except ValueError:
            continue

        xmin, xmax = min(x1, x2), max(x1, x2)
        ymin, ymax = min(y1, y2), max(y1, y2)
        if xmax > xmin and ymax > ymin:
            boxes.append((xmin, ymin, xmax, ymax))
    return boxes


def load_annotation_boxes(annotation_path: Path) -> list[BoundingBox]:
    """Load defect bounding boxes from either `.txt` or `.xml` annotation file."""
    suffix = annotation_path.suffix.lower()
    if suffix == ".txt":
        return parse_txt_boxes(annotation_path)
    if suffix == ".xml":
        return parse_xml_boxes(annotation_path)
    raise ValueError(f"Unsupported annotation format: {annotation_path}")


def _grid_positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= patch_size:
        return [0]
    positions = list(range(0, length - patch_size + 1, stride))
    last_pos = length - patch_size
    if positions[-1] != last_pos:
        positions.append(last_pos)
    return positions


def _intersection_area(box_a: BoundingBox, box_b: BoundingBox) -> int:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _box_area(box: BoundingBox) -> int:
    return max(1, (box[2] - box[0]) * (box[3] - box[1]))


def slice_image_into_patches(
    image_bgr: np.ndarray,
    defect_boxes: Sequence[BoundingBox],
    patch_size: int = 256,
    stride: int | None = None,
    min_defect_coverage: float = 0.25,
    max_good_per_image: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Slice a PCB image into `(good_patches, bad_patches)` of shape `(patch_size, patch_size, 3)`."""
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    step = stride if (stride is not None and stride > 0) else patch_size

    h, w = image_bgr.shape[:2]
    pad_bottom = max(0, patch_size - h)
    pad_right = max(0, patch_size - w)
    if pad_bottom > 0 or pad_right > 0:
        working = cv2.copyMakeBorder(
            image_bgr,
            0,
            pad_bottom,
            0,
            pad_right,
            borderType=cv2.BORDER_REFLECT_101,
        )
    else:
        working = image_bgr

    work_h, work_w = working.shape[:2]
    good_patches: list[np.ndarray] = []
    bad_patches: list[np.ndarray] = []
    visited_origins: set[tuple[int, int]] = set()

    # 1. Extract defect-centered bad patches so every annotated defect is represented
    for xmin, ymin, xmax, ymax in defect_boxes:
        cx = (xmin + xmax) // 2
        cy = (ymin + ymax) // 2
        px1 = max(0, min(cx - patch_size // 2, work_w - patch_size))
        py1 = max(0, min(cy - patch_size // 2, work_h - patch_size))
        origin = (px1, py1)
        if origin not in visited_origins:
            visited_origins.add(origin)
            bad_patches.append(working[py1 : py1 + patch_size, px1 : px1 + patch_size].copy())

    # 2. Slide regular grid across image for defect-free `good` patches and remaining `bad` patches
    xs = _grid_positions(work_w, patch_size, step)
    ys = _grid_positions(work_h, patch_size, step)

    for py1 in ys:
        for px1 in xs:
            origin = (px1, py1)
            if origin in visited_origins:
                continue

            patch_box: BoundingBox = (px1, py1, px1 + patch_size, py1 + patch_size)
            overlaps = [
                _intersection_area(patch_box, dbox) / _box_area(dbox)
                for dbox in defect_boxes
                if _intersection_area(patch_box, dbox) > 0
            ]

            crop = working[py1 : py1 + patch_size, px1 : px1 + patch_size]
            if not overlaps:
                if max_good_per_image is None or len(good_patches) < max_good_per_image:
                    good_patches.append(crop.copy())
            elif max(overlaps) >= min_defect_coverage:
                bad_patches.append(crop.copy())
            # Partial boundary slivers (0 < overlap < min_defect_coverage) are skipped
            # to prevent contaminating the PatchCore normal memory bank (`good/`).

    return good_patches, bad_patches


def _index_annotations(search_root: Path, fmt: str) -> dict[str, Path]:
    allowed_exts = {".txt", ".xml"} if fmt == "auto" else {f".{fmt}"}
    index: dict[str, Path] = {}
    if not search_root.is_dir():
        return index

    for path in sorted(search_root.rglob("*")):
        if path.is_file() and path.suffix.lower() in allowed_exts:
            # Prefer XML over TXT only if duplicate stem in `auto` mode and not already recorded
            index.setdefault(path.stem, path)
    return index


def _find_annotation_for_image(
    image_path: Path,
    annotation_index: dict[str, Path],
    fmt: str,
) -> Path | None:
    exts = [".xml", ".txt"] if fmt == "auto" else [f".{fmt}"]
    candidates_stems = [image_path.stem]
    if image_path.stem.endswith("_test"):
        candidates_stems.append(image_path.stem[: -len("_test")])

    for stem in candidates_stems:
        for ext in exts:
            sibling = image_path.with_name(f"{stem}{ext}")
            if sibling.is_file():
                return sibling
        if stem in annotation_index:
            return annotation_index[stem]
    return None


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    annotations_dir: Path | None = None,
    patch_size: int = 256,
    stride: int | None = None,
    annotation_format: str = "auto",
    min_defect_coverage: float = 0.25,
    max_good_per_image: int | None = None,
) -> dict[str, int]:
    """Process raw PCB images + TXT/XML annotations into `output_dir/good` and `output_dir/bad`."""
    good_dir = output_dir / "good"
    bad_dir = output_dir / "bad"
    good_dir.mkdir(parents=True, exist_ok=True)
    bad_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_dir}")

    ann_root = annotations_dir if annotations_dir is not None else raw_dir
    annotation_index = _index_annotations(ann_root, annotation_format)

    all_images = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    image_stems = {p.stem for p in all_images}

    images_processed = 0
    good_saved = 0
    bad_saved = 0

    for img_path in all_images:
        # Skip DeepPCB `<id>_temp` template boards when paired `<id>_test` sample exists
        if img_path.stem.endswith("_temp"):
            base_id = img_path.stem[: -len("_temp")]
            if f"{base_id}_test" in image_stems:
                continue

        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            continue

        ann_path = _find_annotation_for_image(img_path, annotation_index, annotation_format)
        boxes = load_annotation_boxes(ann_path) if ann_path is not None else []

        good_patches, bad_patches = slice_image_into_patches(
            image_bgr=image_bgr,
            defect_boxes=boxes,
            patch_size=patch_size,
            stride=stride,
            min_defect_coverage=min_defect_coverage,
            max_good_per_image=max_good_per_image,
        )

        for idx, patch in enumerate(good_patches):
            out_path = good_dir / f"{img_path.stem}_good_{idx:04d}.png"
            cv2.imwrite(str(out_path), patch)
            good_saved += 1

        for idx, patch in enumerate(bad_patches):
            out_path = bad_dir / f"{img_path.stem}_bad_{idx:04d}.png"
            cv2.imwrite(str(out_path), patch)
            bad_saved += 1

        images_processed += 1

    return {
        "images_processed": images_processed,
        "good_patches": good_saved,
        "bad_patches": bad_saved,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Slice annotated PCB images (TXT or Pascal VOC XML) into good/bad patches."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_dataset",
        help="Input directory containing raw PCB images (and annotations)",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=None,
        help="Optional separate directory containing .txt or .xml annotations",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "dataset",
        help="Destination dataset folder (creates `good/` and `bad/` subfolders)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=256,
        help="Square crop size in pixels (default: 256)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Sliding window stride in pixels (defaults to --patch-size)",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "txt", "xml"],
        default="auto",
        help="Annotation file format: txt (`x1 y1 x2 y2 ...`), xml (Pascal VOC), or auto",
    )
    parser.add_argument(
        "--min-defect-coverage",
        type=float,
        default=0.25,
        help="Minimum fraction of a defect box inside a grid patch to label it bad (default: 0.25)",
    )
    parser.add_argument(
        "--max-good-per-image",
        type=int,
        default=None,
        help="Optional cap on good patches saved per raw image",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    stats = prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        annotations_dir=args.annotations_dir,
        patch_size=args.patch_size,
        stride=args.stride,
        annotation_format=args.format,
        min_defect_coverage=args.min_defect_coverage,
        max_good_per_image=args.max_good_per_image,
    )
    print(
        f"[prepare_dataset] Processed {stats['images_processed']} images -> "
        f"good: {stats['good_patches']} ({args.output_dir / 'good'}), "
        f"bad: {stats['bad_patches']} ({args.output_dir / 'bad'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
