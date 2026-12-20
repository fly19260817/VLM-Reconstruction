#!/usr/bin/env python3
"""Compare completed runs: summary table, paired stratified bootstrap CIs, and 10-class grid."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vlm_recon.config import BOOTSTRAP_RESAMPLES, DEFAULT_SEED, get_project_paths
from vlm_recon.data import get_first_per_class_indices, images_uint8_to_float, load_stl10_splits
from vlm_recon.metrics import stratified_paired_bootstrap_ci
from vlm_recon.utils import load_json, save_json
from vlm_recon.viz import save_comparison_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare pilot or diagnostic runs.")
    parser.add_argument("--work-dir", type=str, default="artifacts")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "holdout"])
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Run IDs under runs/ to compare (default: full_s<seed> fixed_s<seed> pool_s<seed>).",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--grid-out", type=str, default="", help="Optional output PNG path.")
    return parser.parse_args()


def _format_markdown_table(summaries: list[dict[str, Any]]) -> str:
    header = (
        "| Run | PSNR ↑ | 16×16 PSNR ↑ | RGB MAE ↓ | Mismatch PSNR | Win Rate | Time (s) | Peak Mem (GiB) | Params |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for s in summaries:
        m = s["metrics"]
        rows.append(
            f"| {s['run_id']} "
            f"| {m['psnr_mean']:.2f} "
            f"| {m['lowfreq_psnr_16_mean']:.2f} "
            f"| {m['rgb_mae_mean']:.3f} "
            f"| {m['mismatch_psnr_mean']:.2f} "
            f"| {100.0 * m['win_rate']:.1f}% ({m['win_count']}/{m['total_samples']}) "
            f"| {s['elapsed_seconds']:.1f} "
            f"| {s['peak_memory_gib']:.2f} "
            f"| {s['trainable_params']:,} |"
        )
    return "\n".join(rows)


def main() -> None:
    args = parse_args()
    paths = get_project_paths(args.work_dir)
    suffix = f"_{args.eval_split}" if args.eval_split != "val" else ""
    run_ids = args.runs or [
        f"full_s{args.seed}{suffix}",
        f"fixed_s{args.seed}{suffix}",
        f"pool_s{args.seed}{suffix}",
    ]

    summaries: list[dict[str, Any]] = []
    per_image: dict[str, dict[str, Any]] = {}
    preds_map: dict[str, torch.Tensor] = {}

    for rid in run_ids:
        rdir = paths["runs_dir"] / rid
        if not (rdir / "summary.json").exists():
            raise FileNotFoundError(f"Missing run summary: {rdir / 'summary.json'}")
        summaries.append(load_json(rdir / "summary.json"))
        per_image[rid] = load_json(rdir / "per_image_metrics.json")
        eval_out = torch.load(rdir / "eval_outputs.pt", map_location="cpu", weights_only=False)
        preds_map[rid] = eval_out["preds"].to(torch.float32)

    splits = load_stl10_splits(paths["cache_dir"])
    eval_images = images_uint8_to_float(splits[f"{args.eval_split}_images"])
    eval_labels = splits[f"{args.eval_split}_labels"]
    class_names = splits.get("class_names", [str(i) for i in range(10)])

    table_md = _format_markdown_table(summaries)
    print(table_md)

    # Paired class-stratified bootstrap: first run vs every other run
    bootstrap_results: dict[str, Any] = {}
    if len(run_ids) >= 2:
        anchor = run_ids[0]
        anchor_psnr = np.array(per_image[anchor]["psnr"], dtype=np.float64)
        labels_np = eval_labels.numpy()
        print("\nPaired class-stratified bootstrap 95% CI (PSNR diff):")
        for other in run_ids[1:]:
            other_psnr = np.array(per_image[other]["psnr"], dtype=np.float64)
            ci = stratified_paired_bootstrap_ci(
                anchor_psnr,
                other_psnr,
                labels_np,
                n_resamples=args.bootstrap_resamples,
            )
            key = f"{anchor} - {other}"
            bootstrap_results[key] = ci
            print(
                f"  {key}: {ci['mean_diff']:+.3f} dB "
                f"95% CI [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}]"
            )

    # Save 10-class visual grid (first sample of each class in predetermined order)
    indices = get_first_per_class_indices(eval_labels)
    row_labels = [f"{cls}: {class_names[cls]}" for cls in range(len(indices))]
    columns: list[tuple[str, torch.Tensor]] = [("Input", eval_images)]
    for rid in run_ids:
        columns.append((rid, preds_map[rid]))

    grid_path = (
        Path(args.grid_out)
        if args.grid_out
        else paths["outputs_dir"] / f"{args.eval_split}_{args.seed}.png"
    )
    save_comparison_grid(
        columns=columns,
        indices=indices,
        row_labels=row_labels,
        out_path=grid_path,
        title=f"STL-10 {args.eval_split} (seed={args.seed}, first image per class)",
    )
    print(f"\n[compare] Grid saved to: {grid_path}")

    report_path = paths["outputs_dir"] / f"compare_{args.eval_split}_s{args.seed}.json"
    save_json(
        report_path,
        {
            "run_ids": run_ids,
            "eval_split": args.eval_split,
            "summaries": summaries,
            "bootstrap": bootstrap_results,
            "grid_path": str(grid_path),
        },
    )
    print(f"[compare] Report saved to: {report_path}")


if __name__ == "__main__":
    main()
