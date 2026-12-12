# Brain Tumor Detection (YOLOv8)

End-to-end computer vision pipeline built with **Ultralytics YOLOv8** and **PyTorch** to detect `Brain-Tumor` and `no-tumor` in brain MRI images.

> **Disclaimer:** This project is for educational, portfolio, and research demonstration purposes only and is **not** intended for clinical diagnosis or medical decision-making.

## Project Structure

- `Project/download_dataset.py` — Downloads the dataset via Roboflow API and organizes `train`, `val`, and `test` splits (`images/` and `labels/`) along with `data.yaml`.
- `Project/train.py` — Trains the YOLOv8 model and saves checkpoints, logs, and training artifacts.
- `Project/evaluate.py` — Evaluates the trained model on validation/test splits and generates metrics and plots.
- `Project/predict.py` — Runs inference on custom images or folders and saves annotated outputs and summary JSON.
- `Project/requirements.txt` — Python dependencies for the project.

## Setup

1. Create and activate the virtual environment (`venv`) and install dependencies:
   ```bash
   python3 -m venv venv
   ./venv/bin/pip install -r Project/requirements.txt