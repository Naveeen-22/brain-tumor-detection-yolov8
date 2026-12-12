"""Evaluate trained YOLOv8 weights on a dataset split and save test artifacts."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from train import extract_val_summary, select_device


def resolve_best_weights(requested: Path | None, project_root: Path) -> Path:
    """Locate best.pt in Project/models or Project/runs."""
    if requested is not None:
        resolved = requested.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Requested weights not found: {resolved}")
        return resolved

    candidates = [
        project_root / "models" / "best.pt",
        project_root / "runs" / "brain_tumor_yolov8n" / "weights" / "best.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not locate best.pt in Project/models or Project/runs.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for YOLOv8 evaluation."""
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 weights on test/val split.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to trained weights (.pt)")
    parser.add_argument(
        "--data",
        type=Path,
        default=project_root / "dataset" / "data.yaml",
        help="Path to dataset data.yaml",
    )
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate")
    parser.add_argument("--imgsz", type=int, default=416, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. mps, cpu, 0)")
    parser.add_argument("--name", type=str, default="brain_tumor_yolov8n_test", help="Run name under Project/runs")
    return parser.parse_args()


def copy_eval_plots(eval_dir: Path, dest_dir: Path) -> list[str]:
    """Copy evaluation plots from the Ultralytics run folder into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for filename in (
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxPR_curve.png",
        "BoxF1_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
    ):
        src = eval_dir / filename
        if src.is_file():
            shutil.copy2(src, dest_dir / filename)
            copied.append(str(dest_dir / filename))
    return copied


def main() -> int:
    """Run YOLOv8 evaluation on the specified split and save metrics/plots."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    weights_path = resolve_best_weights(args.weights, project_root)
    device = select_device(args.device)
    runs_dir = project_root / "runs"
    outputs_dir = project_root / "outputs"
    split_outputs_dir = outputs_dir / args.split

    print(f"Using weights: {weights_path}")
    print(f"Using device: {device}")
    print(f"Evaluating split '{args.split}' from: {data_yaml}")

    model = YOLO(str(weights_path))
    eval_results = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(runs_dir),
        name=args.name,
        exist_ok=True,
        plots=True,
    )
    eval_dir = Path(getattr(eval_results, "save_dir", None) or model.validator.save_dir)
    copied_plots = copy_eval_plots(eval_dir, split_outputs_dir)

    summary = extract_val_summary(eval_results, model.names)
    summary["split"] = args.split
    summary["weights"] = str(weights_path)
    summary["eval_dir"] = str(eval_dir)
    summary["device"] = device
    summary["plots"] = copied_plots

    metrics_file = outputs_dir / f"{args.split}_metrics.json"
    metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nEvaluation Summary ({args.split}):")
    print(json.dumps(summary, indent=2))
    print(f"Saved metrics to: {metrics_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
