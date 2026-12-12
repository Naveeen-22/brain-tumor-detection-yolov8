"""Download Brain Tumor dataset from Roboflow and map into Project/dataset."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import yaml
from dotenv import load_dotenv
from roboflow import Roboflow

WORKSPACE = "think-tank-dt0nl"
PROJECT_SLUG = "brain-tumor-bsq3w"
VERSION = 5
FORMAT = "yolov8"

SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test",
}


def copy_split_files(src_dir: Path, dst_dir: Path, suffix_filter: str | None = None) -> int:
    """Copy files from src_dir to dst_dir, optionally filtering by file suffix."""
    if not src_dir.is_dir():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in src_dir.iterdir():
        if not item.is_file():
            continue
        if suffix_filter is not None and item.suffix.lower() != suffix_filter:
            continue
        shutil.copy2(item, dst_dir / item.name)
        count += 1
    return count


def build_data_yaml(raw_yaml_path: Path, dataset_dir: Path, has_test: bool) -> Path:
    """Create Project/dataset/data.yaml with paths relative to data.yaml's directory."""
    raw_cfg = yaml.safe_load(raw_yaml_path.read_text(encoding="utf-8")) or {}

    updated_cfg: dict = {
        "train": "images/train",
        "val": "images/val",
    }
    if has_test:
        updated_cfg["test"] = "images/test"

    if "nc" in raw_cfg:
        updated_cfg["nc"] = raw_cfg["nc"]
    if "names" in raw_cfg:
        updated_cfg["names"] = raw_cfg["names"]
    elif "nc" in raw_cfg:
        updated_cfg["names"] = [f"class_{i}" for i in range(int(raw_cfg["nc"]))]
    if "roboflow" in raw_cfg:
        updated_cfg["roboflow"] = raw_cfg["roboflow"]

    out_yaml = dataset_dir / "data.yaml"
    out_yaml.write_text(yaml.safe_dump(updated_cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def main() -> int:
    """Download the Roboflow dataset and map splits into Project/dataset."""
    project_root = Path(__file__).resolve().parent
    load_dotenv(project_root.parent / ".env")
    load_dotenv(project_root / ".env")

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key or api_key == "API_KEY":
        raise RuntimeError(
            "ROBOFLOW_API_KEY is not set. Export ROBOFLOW_API_KEY in your environment "
            "(or add it to .env) and re-run this script."
        )

    dataset_dir = project_root / "dataset"
    staging_dir = dataset_dir / ".roboflow_tmp"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(WORKSPACE).project(PROJECT_SLUG)
        version = project.version(VERSION)
        downloaded = version.download(FORMAT, location=str(staging_dir), overwrite=True)
        raw_root = Path(downloaded.location)

        counts: dict[str, tuple[int, int]] = {}
        for src_split, dst_split in SPLIT_MAP.items():
            src_split_dir = raw_root / src_split
            if not src_split_dir.is_dir():
                continue
            img_count = copy_split_files(src_split_dir / "images", dataset_dir / "images" / dst_split)
            lbl_count = copy_split_files(
                src_split_dir / "labels",
                dataset_dir / "labels" / dst_split,
                suffix_filter=".txt",
            )
            prev_imgs, prev_lbls = counts.get(dst_split, (0, 0))
            counts[dst_split] = (prev_imgs + img_count, prev_lbls + lbl_count)

        raw_yaml = raw_root / "data.yaml"
        if not raw_yaml.is_file():
            raise FileNotFoundError(f"Expected data.yaml not found in {raw_root}")

        has_test = counts.get("test", (0, 0))[0] > 0
        out_yaml = build_data_yaml(raw_yaml, dataset_dir, has_test=has_test)

        print(f"Dataset mapped into: {dataset_dir}")
        for split in ("train", "val", "test"):
            imgs, lbls = counts.get(split, (0, 0))
            print(f"  {split}: {imgs} images, {lbls} .txt labels")
        print(f"Updated config: {out_yaml}")
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
