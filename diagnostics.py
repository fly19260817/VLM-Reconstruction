#!/usr/bin/env python3
"""Next-round diagnostic suite from 单卡实验设计与初测.md ('下一轮如何决定是否继续').

Stages:
  stage1           32-image overfit ceiling test (2000 steps): full vs pool vs free_latent
  stage2           Spatial conv decoder diagnostic: pool, pool64, and full
  stage3-layers    LLM layer probe (layers 10, 20, 30) with 16x64 queries
  stage3-shape     Token-count x width trade-off (8x128, 16x64, 32x32; 1,024 scalars)
  stage4-multiseed Multi-seed verification (seeds 17, 23, 41) & threshold gate check
  stage4-probe     Frozen 16x64 latent linear classification probe
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vlm_recon.config import (
    DEFAULT_SEED,
    MULTI_SEEDS,
    RGB_8X8_REF_PSNR,
    TrainConfig,
    get_project_paths,
)
from vlm_recon.trainer import default_run_name, run_experiment, run_linear_probe
from vlm_recon.utils import get_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run next-round diagnostic experiments.")
    parser.add_argument(
        "stage",
        choices=[
            "stage1",
            "stage2",
            "stage3-layers",
            "stage3-shape",
            "stage4-multiseed",
            "stage4-probe",
        ],
    )
    parser.add_argument("--work-dir", type=str, default="artifacts")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--overfit-steps", type=int, default=2000)
    parser.add_argument("--overfit-n", type=int, default=32)
    parser.add_argument("--decoder", type=str, default="transformer", choices=["transformer", "conv"])
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "holdout"])
    parser.add_argument("--runs", nargs="*", default=None, help="Run IDs for stage4-probe.")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _print_stage_summary(title: str, results: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    print("| Run | PSNR ↑ | 16×16 PSNR ↑ | RGB MAE ↓ | Mismatch PSNR | Win Rate | Time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for s in results:
        m = s["metrics"]
        print(
            f"| {s['run_id']} | {m['psnr_mean']:.2f} | {m['lowfreq_psnr_16_mean']:.2f} "
            f"| {m['rgb_mae_mean']:.3f} | {m['mismatch_psnr_mean']:.2f} "
            f"| {100.0 * m['win_rate']:.1f}% | {s['elapsed_seconds']:.1f} |"
        )


def main() -> None:
    args = parse_args()
    paths = get_project_paths(args.work_dir)
    device = get_device(args.device)
    out_dir = paths["outputs_dir"]

    if args.stage == "stage1":
        # 1. Overfit 32 images for 2,000 steps: full, pool, free_latent
        results = []
        for mode in ("free_latent", "pool", "full"):
            cfg = TrainConfig(
                mode=mode,
                decoder_type=args.decoder,
                num_queries=16,
                bottleneck_dim=64,
                seed=args.seed,
                steps=args.overfit_steps,
                overfit_n=args.overfit_n,
                precision=args.precision,
            )
            results.append(run_experiment(cfg, work_dir=args.work_dir, device=device))
        _print_stage_summary("Stage 1: 32-Image Overfit Ceiling Test", results)
        free_psnr = results[0]["metrics"]["psnr_mean"]
        print(
            f"\nDiagnostic check: free_latent PSNR = {free_psnr:.2f} dB "
            f"(target threshold ~25.0 dB)."
        )
        save_json(out_dir / f"diag_stage1_s{args.seed}.json", {"results": results})

    elif args.stage == "stage2":
        # 2. Shared decoder capacity: conv decoder on pool (4x4), pool64 (8x8), and full (4x4)
        results = []
        for mode in ("pool", "pool64", "full"):
            cfg = TrainConfig(
                mode=mode,
                decoder_type="conv",
                num_queries=16,
                bottleneck_dim=64,
                seed=args.seed,
                steps=args.steps,
                precision=args.precision,
                eval_split=args.eval_split,
            )
            results.append(run_experiment(cfg, work_dir=args.work_dir, device=device))
        _print_stage_summary("Stage 2: Spatial Conv Decoder & 64-Token Diagnostic", results)
        save_json(out_dir / f"diag_stage2_s{args.seed}.json", {"results": results})

    elif args.stage == "stage3-layers":
        # 3a. Intermediate layer probe: layers 10, 20, 30
        results = []
        for layer_idx in (10, 20, 30):
            cfg = TrainConfig(
                mode="full",
                decoder_type=args.decoder,
                num_queries=16,
                bottleneck_dim=64,
                layer_index=layer_idx,
                seed=args.seed,
                steps=args.steps,
                precision=args.precision,
                eval_split=args.eval_split,
            )
            results.append(run_experiment(cfg, work_dir=args.work_dir, device=device))
        _print_stage_summary("Stage 3a: LLM Layer Probe (10 / 20 / 30)", results)
        save_json(out_dir / f"diag_stage3_layers_s{args.seed}.json", {"results": results})

    elif args.stage == "stage3-shape":
        # 3b. Fixed 1,024-scalar bottleneck shapes: 8x128, 16x64, 32x32
        results = []
        for n_q, b_dim in ((8, 128), (16, 64), (32, 32)):
            cfg = TrainConfig(
                mode="full",
                decoder_type="transformer",  # non-square 8 and 32 require transformer decoder
                num_queries=n_q,
                bottleneck_dim=b_dim,
                seed=args.seed,
                steps=args.steps,
                precision=args.precision,
                eval_split=args.eval_split,
            )
            results.append(run_experiment(cfg, work_dir=args.work_dir, device=device))
        _print_stage_summary("Stage 3b: Bottleneck Shape (8x128 / 16x64 / 32x32)", results)
        save_json(out_dir / f"diag_stage3_shape_s{args.seed}.json", {"results": results})

    elif args.stage == "stage4-multiseed":
        # 4a. Multi-seed check (17, 23, 41): full vs pool
        results = []
        full_psnrs, pool_psnrs = [], []
        for s in MULTI_SEEDS:
            cfg_pool = TrainConfig(
                mode="pool",
                decoder_type=args.decoder,
                seed=s,
                steps=args.steps,
                precision=args.precision,
                eval_split=args.eval_split,
            )
            cfg_full = TrainConfig(
                mode="full",
                decoder_type=args.decoder,
                seed=s,
                steps=args.steps,
                precision=args.precision,
                eval_split=args.eval_split,
            )
            res_pool = run_experiment(cfg_pool, work_dir=args.work_dir, device=device)
            res_full = run_experiment(cfg_full, work_dir=args.work_dir, device=device)
            results.extend([res_full, res_pool])
            full_psnrs.append(res_full["metrics"]["psnr_mean"])
            pool_psnrs.append(res_pool["metrics"]["psnr_mean"])

        diffs = np.array(full_psnrs) - np.array(pool_psnrs)
        gate_pass = bool(
            np.mean(full_psnrs) > RGB_8X8_REF_PSNR and np.all(diffs >= 0.5)
        )
        _print_stage_summary("Stage 4a: Multi-Seed Verification (17 / 23 / 41)", results)
        print(
            f"\nMulti-seed mean full={np.mean(full_psnrs):.2f} dB, "
            f"mean pool={np.mean(pool_psnrs):.2f} dB, "
            f"mean diff={np.mean(diffs):+.2f} dB (per-seed: {[round(float(d), 3) for d in diffs]})."
        )
        print(
            f"Scale-up gate (> {RGB_8X8_REF_PSNR} dB and >= +0.5 dB over pool): "
            f"{'PASS' if gate_pass else 'NOT MET'}"
        )
        save_json(
            out_dir / f"diag_stage4_multiseed_{args.decoder}.json",
            {
                "seeds": list(MULTI_SEEDS),
                "full_psnrs": full_psnrs,
                "pool_psnrs": pool_psnrs,
                "diffs": [float(d) for d in diffs],
                "gate_pass": gate_pass,
                "results": results,
            },
        )

    elif args.stage == "stage4-probe":
        # 4b. Linear classification probe on frozen bottleneck latents
        run_ids = args.runs or [
            default_run_name(TrainConfig(mode=m, decoder_type=args.decoder, seed=args.seed))
            for m in ("full", "fixed", "pool")
        ]
        probe_results = []
        for rid in run_ids:
            rdir = paths["runs_dir"] / rid
            if not (rdir / "checkpoint.pt").exists():
                raise FileNotFoundError(f"Checkpoint not found for linear probe: {rdir / 'checkpoint.pt'}")
            res = run_linear_probe(
                run_dir=rdir,
                work_dir=args.work_dir,
                eval_split=args.eval_split,
                device=device,
                seed=args.seed,
            )
            probe_results.append(res)
        print(json.dumps(probe_results, indent=2, ensure_ascii=False))
        save_json(out_dir / f"diag_stage4_probe_{args.eval_split}.json", {"results": probe_results})


if __name__ == "__main__":
    main()
