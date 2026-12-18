"""Train Anomalib PatchCore on local PCB patches and export ONNX weights to `outputs/model`."""

from __future__ import annotations

import argparse
import inspect
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import LocalInspectionConfig

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _count_images(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(
        1
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def train_and_export_patchcore(
    dataset_dir: Path,
    output_dir: Path,
    backbone: str = "resnet18",
    layers: Sequence[str] = ("layer2", "layer3"),
    image_size: int = 256,
    train_batch_size: int = 16,
    eval_batch_size: int = 16,
    coreset_sampling_ratio: float = 0.1,
    num_neighbors: int = 9,
    normal_split_ratio: float = 0.1,
    num_workers: int = 0,
    accelerator: str = "auto",
) -> Path:
    """Fit PatchCore using `anomalib.data.Folder` and `anomalib.engine.Engine`, then export ONNX."""
    try:
        import torch
        from anomalib.data import Folder
        from anomalib.deploy import ExportType
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies (`anomalib`, `torch`) are not installed. "
            'Install them with: pip install -e ".[train]"'
        ) from exc

    good_dir = dataset_dir / "good"
    bad_dir = dataset_dir / "bad"
    good_count = _count_images(good_dir)
    bad_count = _count_images(bad_dir)

    if good_count == 0:
        raise FileNotFoundError(
            f"No training images found in {good_dir}. "
            "Run `python scripts/prepare_dataset.py` first to populate `data/dataset/good`."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    abnormal_dir: str | None = "bad" if bad_count > 0 else None

    folder_kwargs: dict[str, object] = {
        "name": "pcb_inspection",
        "root": str(dataset_dir),
        "normal_dir": "good",
        "abnormal_dir": abnormal_dir,
        "train_batch_size": train_batch_size,
        "eval_batch_size": eval_batch_size,
        "num_workers": num_workers,
    }
    folder_params = inspect.signature(Folder.__init__).parameters
    if "image_size" in folder_params:
        folder_kwargs["image_size"] = (image_size, image_size)
    if "normal_split_ratio" in folder_params:
        folder_kwargs["normal_split_ratio"] = normal_split_ratio

    datamodule = Folder(**folder_kwargs)  # type: ignore[arg-type]

    patchcore_kwargs: dict[str, object] = {
        "backbone": backbone,
        "layers": list(layers),
        "coreset_sampling_ratio": coreset_sampling_ratio,
        "num_neighbors": num_neighbors,
    }
    patchcore_params = inspect.signature(Patchcore.__init__).parameters
    if "visualizer" in patchcore_params:
        patchcore_kwargs["visualizer"] = False
    if "pre_processor" in patchcore_params and hasattr(Patchcore, "configure_pre_processor"):
        patchcore_kwargs["pre_processor"] = Patchcore.configure_pre_processor(
            image_size=(image_size, image_size)
        )

    model = Patchcore(**patchcore_kwargs)  # type: ignore[arg-type]

    engine = Engine(
        default_root_dir=str(output_dir),
        accelerator=accelerator,
        devices=1,
    )

    print(
        f"[train_patchcore] Starting training (good={good_count}, bad={bad_count}, "
        f"backbone={backbone}, image_size={image_size})"
    )
    engine.fit(model=model, datamodule=datamodule)

    # Strip internal PreProcessor before ONNX export so exported model accepts
    # standard ImageNet-normalized NCHW float32 inputs from OnnxAnomalyScorer.
    model = model.cpu()
    if hasattr(model, "pre_processor"):
        model.pre_processor = torch.nn.Identity()

    export_kwargs: dict[str, object] = {
        "model": model,
        "export_type": ExportType.ONNX,
        "export_root": str(output_dir),
        "input_size": (image_size, image_size),
    }
    export_params = inspect.signature(engine.export).parameters
    try:
        exported_result = engine.export(**export_kwargs)  # type: ignore[arg-type]
    except Exception:
        if "onnx_kwargs" in export_params:
            export_kwargs["onnx_kwargs"] = {"dynamo": False}
            exported_result = engine.export(**export_kwargs)  # type: ignore[arg-type]
        else:
            raise

    if exported_result is None:
        raise RuntimeError("Anomalib ONNX export returned None.")
    exported_path = Path(exported_result)

    canonical_onnx_path = output_dir / "model.onnx"
    if exported_path.is_file() and exported_path.resolve() != canonical_onnx_path.resolve():
        try:
            import onnx

            onnx_proto = onnx.load(str(exported_path), load_external_data=True)
            onnx.save_model(
                onnx_proto,
                str(canonical_onnx_path),
                save_as_external_data=False,
            )
            print(
                f"[train_patchcore] Saved self-contained ONNX model to canonical path: {canonical_onnx_path}"
            )
        except Exception:
            shutil.copy2(exported_path, canonical_onnx_path)
            sidecar_data = exported_path.with_name(f"{exported_path.name}.data")
            if sidecar_data.is_file():
                shutil.copy2(sidecar_data, canonical_onnx_path.with_name("model.onnx.data"))
            print(f"[train_patchcore] Copied ONNX model to canonical path: {canonical_onnx_path}")
        return canonical_onnx_path

    print(f"[train_patchcore] Exported ONNX model: {exported_path}")
    return exported_path


def build_arg_parser() -> argparse.ArgumentParser:
    defaults = LocalInspectionConfig()
    parser = argparse.ArgumentParser(
        description="Train Anomalib PatchCore model and export ONNX artifact to outputs/model."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=defaults.dataset_dir,
        help="Path to dataset folder containing `good/` and `bad/`",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=defaults.model_dir,
        help="Output directory for checkpoints and ONNX export (default: outputs/model)",
    )
    parser.add_argument("--backbone", type=str, default="resnet18", help="Feature backbone")
    parser.add_argument(
        "--layers",
        nargs="+",
        default=["layer2", "layer3"],
        help="Backbone feature layers to extract (e.g., --layers layer1 layer2 layer3)",
    )
    parser.add_argument("--image-size", type=int, default=256, help="Input image size (square)")
    parser.add_argument("--train-batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--eval-batch-size", type=int, default=16, help="Evaluation batch size")
    parser.add_argument(
        "--coreset-sampling-ratio",
        type=float,
        default=0.1,
        help="Coreset subsampling ratio in (0, 1]",
    )
    parser.add_argument("--num-neighbors", type=int, default=9, help="k-NN neighbors for scoring")
    parser.add_argument(
        "--normal-split-ratio",
        type=float,
        default=0.1,
        help="Fraction of normal images reserved for internal validation (default: 0.1)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes (0 is safest on Windows)",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        help="PyTorch Lightning accelerator (`auto`, `cpu`, `gpu`)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    train_and_export_patchcore(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        backbone=args.backbone,
        layers=args.layers,
        image_size=args.image_size,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        coreset_sampling_ratio=args.coreset_sampling_ratio,
        num_neighbors=args.num_neighbors,
        normal_split_ratio=args.normal_split_ratio,
        num_workers=args.num_workers,
        accelerator=args.accelerator,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
