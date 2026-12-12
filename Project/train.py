"""Train a YOLOv8 model on the Brain Tumor dataset and organize outputs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def select_device(requested: str | None) -> str:
    """Select training device automatically when not explicitly specified."""
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for YOLOv8 training."""
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train YOLOv8 on Brain Tumor dataset.")
    parser.add_argument(
        "--data",
        type=Path,
        default=project_root / "dataset" / "data.yaml",
        help="Path to dataset data.yaml",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained YOLOv8 weights name or path",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=416, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker count")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. mps, cpu, 0)")
    parser.add_argument("--name", type=str, default="brain_tumor_yolov8n", help="Run name under Project/runs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def resolve_weights_path(model_arg: str, models_dir: Path) -> str:
    """Store downloaded standard weights inside Project/models when using a bare weight name."""
    candidate = Path(model_arg)
    if candidate.is_file() or candidate.is_absolute() or len(candidate.parts) > 1:
        return str(candidate)
    models_dir.mkdir(parents=True, exist_ok=True)
    return str(models_dir / model_arg)


def copy_artifacts(run_dir: Path, val_dir: Path, models_dir: Path, outputs_dir: Path) -> None:
    """Copy best/last weights to Project/models and metrics/plots to Project/outputs."""
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    weights_dir = run_dir / "weights"
    for weight_name in ("best.pt", "last.pt"):
        src = weights_dir / weight_name
        if src.is_file():
            shutil.copy2(src, models_dir / weight_name)

    for src_dir in (run_dir, val_dir):
        if not src_dir.is_dir():
            continue
        for filename in (
            "results.csv",
            "results.png",
            "args.yaml",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "BoxPR_curve.png",
            "BoxF1_curve.png",
            "BoxP_curve.png",
            "BoxR_curve.png",
            "PR_curve.png",
            "F1_curve.png",
        ):
            src = src_dir / filename
            if src.is_file():
                shutil.copy2(src, outputs_dir / filename)


def extract_val_summary(val_results: object, class_names: dict[int, str]) -> dict:
    """Extract overall and per-class validation metrics from Ultralytics DetMetrics."""
    box = val_results.box
    per_class = []
    for idx, class_idx in enumerate(box.ap_class_index.tolist()):
        p, r, ap50, ap = box.class_result(idx)
        per_class.append(
            {
                "class_id": int(class_idx),
                "class_name": class_names.get(int(class_idx), str(class_idx)),
                "precision": round(float(p), 6),
                "recall": round(float(r), 6),
                "mAP50": round(float(ap50), 6),
                "mAP50_95": round(float(ap), 6),
            }
        )

    return {
        "overall": {
            "precision": round(float(box.mp), 6),
            "recall": round(float(box.mr), 6),
            "mAP50": round(float(box.map50), 6),
            "mAP50_95": round(float(box.map), 6),
            "fitness": round(float(val_results.fitness), 6),
        },
        "per_class": per_class,
        "speed_ms_per_image": {k: round(float(v), 3) for k, v in val_results.speed.items()},
    }


def main() -> int:
    """Run YOLOv8 training, validate best checkpoint, and export clean outputs."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    models_dir = project_root / "models"
    runs_dir = project_root / "runs"
    outputs_dir = project_root / "outputs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    weights_path = resolve_weights_path(args.model, models_dir)

    print(f"Using device: {device}")
    print(f"Dataset config: {data_yaml}")
    print(f"Base weights: {weights_path}")

    model = YOLO(weights_path)
    train_results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        device=device,
        project=str(runs_dir),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        plots=True,
        save=True,
    )

    run_dir = Path(getattr(train_results, "save_dir", None) or model.trainer.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    eval_weights = best_weights if best_weights.is_file() else (run_dir / "weights" / "last.pt")

    best_model = YOLO(str(eval_weights))
    val_results = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(runs_dir),
        name=f"{args.name}_val",
        exist_ok=True,
        plots=True,
    )
    val_dir = Path(getattr(val_results, "save_dir", None) or best_model.validator.save_dir)

    copy_artifacts(run_dir, val_dir, models_dir, outputs_dir)

    summary = extract_val_summary(val_results, best_model.names)
    summary["run_dir"] = str(run_dir)
    summary["val_dir"] = str(val_dir)
    summary["best_checkpoint"] = str(models_dir / "best.pt")
    summary["device"] = device

    metrics_file = outputs_dir / "val_metrics.json"
    metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nValidation Summary (best.pt):")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
