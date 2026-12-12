"""Run YOLOv8 inference on sample MRI images and save annotated outputs in Project/outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from evaluate import resolve_best_weights
from train import select_device


def pick_sample_images(dataset_dir: Path, max_samples: int) -> list[Path]:
    """Select balanced Brain-Tumor and no-tumor sample images from the test split."""
    images_dir = dataset_dir / "images" / "test"
    labels_dir = dataset_dir / "labels" / "test"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Test images directory not found: {images_dir}")

    tumor_samples: list[Path] = []
    no_tumor_samples: list[Path] = []
    half = max(1, max_samples // 2)

    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file():
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        class_ids = set()
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts:
                    class_ids.add(parts[0])
        if "0" in class_ids and len(tumor_samples) < half:
            tumor_samples.append(img_path)
        elif "1" in class_ids and "0" not in class_ids and len(no_tumor_samples) < max_samples - half:
            no_tumor_samples.append(img_path)
        if len(tumor_samples) >= half and len(no_tumor_samples) >= max_samples - half:
            break

    selected = tumor_samples + no_tumor_samples
    if not selected:
        selected = sorted(p for p in images_dir.iterdir() if p.is_file())[:max_samples]
    return selected


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for YOLOv8 inference."""
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run YOLOv8 predictions on MRI images.")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Image file or directory (defaults to balanced sample images from dataset/images/test)",
    )
    parser.add_argument("--weights", type=Path, default=None, help="Path to best.pt weights")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "predictions",
        help="Directory to save annotated images and predictions JSON",
    )
    parser.add_argument("--max-samples", type=int, default=6, help="Number of test samples when --source is omitted")
    parser.add_argument("--imgsz", type=int, default=416, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. mps, cpu, 0)")
    return parser.parse_args()


def main() -> int:
    """Run inference and write annotated images + summary JSON to outputs/."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    weights_path = resolve_best_weights(args.weights, project_root)
    device = select_device(args.device)

    if args.source is not None:
        source_arg = args.source.resolve()
        if not source_arg.exists():
            raise FileNotFoundError(f"Input source not found: {source_arg}")
        sources = [source_arg] if source_arg.is_file() else sorted(p for p in source_arg.iterdir() if p.is_file())[: args.max_samples]
    else:
        sources = pick_sample_images(project_root / "dataset", args.max_samples)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using weights: {weights_path}")
    print(f"Using device: {device}")
    print(f"Running predictions on {len(sources)} MRI image(s)...")

    model = YOLO(str(weights_path))
    results = model.predict(
        source=[str(p) for p in sources],
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        save=True,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        verbose=False,
    )

    records = []
    for src_path, res in zip(sources, results):
        detections = []
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            for cls_id, conf_score, xyxy in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
            ):
                detections.append(
                    {
                        "class_id": int(cls_id),
                        "class_name": model.names.get(int(cls_id), str(int(cls_id))),
                        "confidence": round(float(conf_score), 4),
                        "bbox_xyxy": [round(float(v), 2) for v in xyxy],
                    }
                )
        records.append(
            {
                "image": src_path.name,
                "annotated_output": str(Path(res.save_dir) / src_path.name),
                "detections": detections,
            }
        )

    summary_path = out_dir / "predictions_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "weights": str(weights_path),
                "device": device,
                "imgsz": args.imgsz,
                "conf": args.conf,
                "iou": args.iou,
                "num_images": len(records),
                "predictions": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(records, indent=2))
    print(f"Saved annotated images and summary to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
