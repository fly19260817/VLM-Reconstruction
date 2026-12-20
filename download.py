#!/usr/bin/env python3
"""Download SmolVLM-256M-Instruct weights and tanganke/stl10 train split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vlm_recon.config import DEFAULT_DATASET_ID, DEFAULT_MODEL_ID, get_project_paths
from vlm_recon.data import download_stl10_train_split
from vlm_recon.vlm import download_smolvlm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download model weights and STL-10 train split.")
    parser.add_argument("--work-dir", type=str, default="artifacts", help="Base working directory.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--dataset-id", type=str, default=DEFAULT_DATASET_ID)
    parser.add_argument("--skip-model", action="store_true", help="Skip downloading SmolVLM weights.")
    parser.add_argument("--skip-data", action="store_true", help="Skip downloading STL-10 dataset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = get_project_paths(args.work_dir)

    if not args.skip_data:
        ds_path = download_stl10_train_split(paths["data_dir"], dataset_id=args.dataset_id)
        print(f"[download] STL-10 train split ready at: {ds_path}")

    if not args.skip_model:
        model_path = download_smolvlm(paths["model_dir"], model_id=args.model_id)
        print(f"[download] SmolVLM-256M-Instruct ready at: {model_path}")


if __name__ == "__main__":
    main()
