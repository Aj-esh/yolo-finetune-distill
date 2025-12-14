# CNN / YOLO Distillation & Fine-tuning

This repository contains notebooks, configs, and helper code used for **training, distilling, fine-tuning, and validating YOLO models** (e.g., YOLOv8/YOLO11) on custom datasets (e.g., DAWN variants).

## Project structure

- `Distill/`
  - Notebooks for distillation / pretraining / validation
  - `model.py` (student/teacher or related model code)
  - `*.yaml` dataset/config files
  - `ckpt/` (generated checkpoints — **ignored by git**)
- `finetune/`
  - Notebooks + configs for fine-tuning
  - `runs/` (Ultralytics outputs — **ignored by git**)
  - `ft-dataset/` and/or `datasets/` (data — usually **ignored by git**)

## What is tracked vs ignored

To keep the GitHub repository small and reproducible, the `.gitignore` excludes large / generated artifacts, including:

- Model weights/checkpoints (`*.pt`, `*.pth`, `*.ckpt`, ...)
- Training outputs (`runs/`)
- Datasets (`ft-dataset/`, `datasets/`, `data/`) and archives (`*.zip`, `*.tar.gz`, ...)
- Caches (`__pycache__`, `.ipynb_checkpoints`, etc.)

If you *do* want to version a small file that matches an ignore pattern, you can force-add it with `git add -f <path>`.

## Setup

1. Create and activate a Python environment.
2. Install dependencies (typical):
   - `torch`
   - `ultralytics`
   - `opencv-python`
   - `numpy`, `pandas`, `matplotlib`
   - `pyyaml`

Because environments differ (CUDA/CPU), dependencies are not pinned here. If you want, I can add a `requirements.txt` matching your current environment.

## Running

Open the notebooks under `Distill/` or `finetune/` and run cells top-to-bottom.

Typical workflow:

1. Prepare dataset YAML (e.g., `Distill/coco128.yaml` or `finetune/DAWN-subset.yaml`)
2. Pretrain / distill (see `Distill/*.ipynb`)
3. Fine-tune (see `finetune/pretraining.ipynb`)
4. Validate (see `Distill/validation.ipynb` or Ultralytics validation in notebooks)

## Notes

- Do **not** commit private datasets or large binary weights to GitHub.
- If you need to publish weights, prefer GitHub Releases, Hugging Face, or external storage.
