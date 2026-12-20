#!/usr/bin/env python3
"""Main pilot entrypoint: prepare, full, fixed, pool, pool64, free_latent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vlm_recon.config import (
    DEFAULT_DATASET_ID,
    DEFAULT_SEED,
    DEFAULT_SPLIT_SEED,
    TrainConfig,
    get_project_paths,
)
from vlm_recon.data import load_stl10_splits, prepare_stl10_tensors
from vlm_recon.trainer import run_experiment
from vlm_recon.utils import get_device
from vlm_recon.vlm import extract_and_cache_vision_features, resolve_model_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VLM-Reconstruction pilot experiments.")
    parser.add_argument(
        "command",
        choices=["prepare", "full", "fixed", "pool", "pool64", "free_latent"],
        help="Subcommand to execute.",
    )
    parser.add_argument("--work-dir", type=str, default="artifacts")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--decoder", type=str, default="transformer", choices=["transformer", "conv"])
    parser.add_argument("--num-queries", type=int, default=16)
    parser.add_argument("--bottleneck-dim", type=int, default=64)
    parser.add_argument("--layer-index", type=int, default=-1, help="-1=last (30), or 10/20/30")
    parser.add_argument("--decoder-lr", type=float, default=5e-4)
    parser.add_argument("--query-lr", type=float, default=2e-3)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "holdout"])
    parser.add_argument("--overfit-n", type=int, default=0, help=">0 runs N-image overfit ceiling test")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = get_project_paths(args.work_dir)
    device = get_device(args.device)

    if args.command == "prepare":
        splits_path = prepare_stl10_tensors(
            data_dir=paths["data_dir"],
            cache_dir=paths["cache_dir"],
            dataset_id=DEFAULT_DATASET_ID,
            split_seed=DEFAULT_SPLIT_SEED,
        )
        print(f"[prepare] Stratified STL-10 splits ready: {splits_path}")

        splits_payload = load_stl10_splits(paths["cache_dir"])
        model_source = resolve_model_source(paths["model_dir"])
        vis_path = extract_and_cache_vision_features(
            splits_payload=splits_payload,
            model_source=model_source,
            cache_dir=paths["cache_dir"],
            device=device,
            precision=args.precision,
            batch_size=args.batch_size,
        )
        print(f"[prepare] Vision feature cache ready: {vis_path}")
        return

    cfg = TrainConfig(
        mode=args.command,
        decoder_type=args.decoder,
        num_queries=args.num_queries,
        bottleneck_dim=args.bottleneck_dim,
        layer_index=args.layer_index,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        decoder_lr=args.decoder_lr,
        query_lr=args.query_lr,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        precision=args.precision,
        eval_split=args.eval_split,
        overfit_n=args.overfit_n,
        run_name=args.run_name,
    )
    summary = run_experiment(cfg, work_dir=args.work_dir, device=device)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
