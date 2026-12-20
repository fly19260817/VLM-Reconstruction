#!/usr/bin/env python3
"""Compute reference baselines: train mean image and 4x4 / 8x8 / 16x16 RGB area-downsampling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vlm_recon.config import get_project_paths
from vlm_recon.data import images_uint8_to_float, load_stl10_splits
from vlm_recon.metrics import evaluate_rgb_downsample_references, evaluate_train_mean_baseline
from vlm_recon.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute non-learned pixel reference baselines.")
    parser.add_argument("--work-dir", type=str, default="artifacts")
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "holdout"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = get_project_paths(args.work_dir)
    splits = load_stl10_splits(paths["cache_dir"])

    train_images = images_uint8_to_float(splits["train_images"])
    eval_images = images_uint8_to_float(splits[f"{args.eval_split}_images"])

    mean_res = evaluate_train_mean_baseline(train_images, eval_images)
    down_res = evaluate_rgb_downsample_references(eval_images, sizes=(4, 8, 16))

    payload = {
        "eval_split": args.eval_split,
        "train_mean_image": mean_res,
        "rgb_downsample_bilinear_upsample": down_res,
    }
    out_path = paths["outputs_dir"] / f"reference_{args.eval_split}.json"
    save_json(out_path, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[reference] Saved to {out_path}")


if __name__ == "__main__":
    main()
