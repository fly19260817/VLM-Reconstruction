#!/usr/bin/env python3
"""Stage 8-9 Experiment Suite (SmolVLM_STL10_阶段7至9_单卡图像重建实验手册.md).

Subcommands:
  8a          V16 projection ablation P0, P1, P2, P3, P4 (1,000 steps)
  8b          4,000-step long schedule: AE16, V16-P0, H16-P0 (+ optional --proj P*)
  8c          Spatial grid & channel capacity: V64-Narrow, V64-Wide (+ optional --include-v16-wide)
  8d          Complete 96x96 reconstruction of Stage 7 features: PCA-16 (+ optional --vit-layer E3/E6)
  9b          Q16 spatial supervision: Q-Base (optional), Q-Global, Q-Local (+ configurable --proj/--steps)
  compare     Paired stratified bootstrap 95% CIs + summary tables + standalone latent verification
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stage7 import compute_local_color_and_layout_targets, eval_layout_predictions
from stage46 import _build_adamw_param_groups, _get_fixed_train_eval_indices
from vlm_recon.config import BOOTSTRAP_RESAMPLES, DEFAULT_SEED, IMAGE_SIZE, VLM_HIDDEN_SIZE, get_project_paths
from vlm_recon.data import images_uint8_to_float, load_stl10_splits, sample_batch_indices
from vlm_recon.decoders import SpatialConvDecoder
from vlm_recon.metrics import evaluate_reconstructions, per_image_psnr, stratified_paired_bootstrap_ci
from vlm_recon.stage46_models import AE16Autoencoder
from vlm_recon.utils import (
    cosine_warmup_lr_lambda,
    get_autocast_context,
    get_device,
    get_peak_memory_gib,
    load_json,
    reset_peak_memory,
    save_json,
    seed_everything,
)
from vlm_recon.vlm import (
    SmolVLMQueryEncoder,
    extract_and_cache_llm_image_positions,
    load_smolvlm_and_processor,
    load_vision_features,
    pool_vision_features_2x2,
    resolve_model_source,
)


class ConfigurableProjector(nn.Module):
    """P0-P4 projection head from Stage 8A."""

    def __init__(
        self,
        proj_type: str = "P0",
        input_dim: int = VLM_HIDDEN_SIZE,
        bottleneck_dim: int = 64,
        train_mean: torch.Tensor | None = None,
        train_std: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.proj_type = proj_type.upper()
        self.in_norm: nn.Module = nn.LayerNorm(input_dim) if self.proj_type in ("P0", "P1") else nn.Identity()
        self.linear = nn.Linear(input_dim, bottleneck_dim)
        self.out_norm: nn.Module = nn.LayerNorm(bottleneck_dim) if self.proj_type in ("P0", "P2") else nn.Identity()

        if self.proj_type == "P4":
            if train_mean is None or train_std is None:
                raise ValueError("P4 requires train_mean and train_std.")
            self.register_buffer("train_mean", train_mean.detach().clone().to(torch.float32))
            self.register_buffer("train_std", train_std.detach().clone().clamp_min(1e-6).to(torch.float32))
        else:
            self.register_buffer("train_mean", None)
            self.register_buffer("train_std", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.proj_type == "P4":
            x = (x - self.train_mean) / self.train_std
        else:
            x = self.in_norm(x)
        x = self.linear(x)
        return self.out_norm(x)


class Stage89ConvModel(nn.Module):
    """Configurable projector (P0-P4) + Stage 2 SpatialConvDecoder + optional Stage 9B aux head."""

    def __init__(
        self,
        proj_type: str = "P0",
        num_tokens: int = 16,
        input_dim: int = VLM_HIDDEN_SIZE,
        bottleneck_dim: int = 64,
        train_mean: torch.Tensor | None = None,
        train_std: torch.Tensor | None = None,
        aux_mode: str = "none",  # none | global | local
        seed_for_shared_init: int | None = None,
    ) -> None:
        super().__init__()
        # Ensure P0-P4 share identical Linear & CNN initial weights for a given seed
        if seed_for_shared_init is not None:
            seed_everything(seed_for_shared_init)
        self.decoder = SpatialConvDecoder(
            num_tokens=num_tokens,
            input_dim=input_dim,
            bottleneck_dim=bottleneck_dim,
            base_channels=192,
            image_size=IMAGE_SIZE,
        )
        for p in self.decoder.bottleneck.parameters():
            p.requires_grad = False

        if seed_for_shared_init is not None:
            seed_everything(seed_for_shared_init + 10000)
        self.projector = ConfigurableProjector(
            proj_type=proj_type,
            input_dim=input_dim,
            bottleneck_dim=bottleneck_dim,
            train_mean=train_mean,
            train_std=train_std,
        )
        self.aux_mode = aux_mode
        if aux_mode in ("global", "local"):
            self.aux_head: nn.Module | None = nn.Linear(bottleneck_dim, 12)  # 2x2x3 = 12 (780 params)
        else:
            self.aux_head = None

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(x)

    def decode_from_bottleneck(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder.decode_from_bottleneck(z)

    def predict_aux(self, z: torch.Tensor) -> torch.Tensor | None:
        if self.aux_head is None:
            return None
        return torch.sigmoid(self.aux_head(z))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_bottleneck(x)
        return self.decode_from_bottleneck(z), z


def _compute_aux_targets(images: torch.Tensor, aux_mode: str) -> torch.Tensor:
    """Compute Stage 9B auxiliary targets of shape (B, 16, 12) in [0, 1].
    - local: 8x8 RGB mean map grouped into 4x4 regions of 2x2x3 (row-major 16 blocks)
    - global: global 2x2x3 RGB mean repeated across all 16 queries
    """
    bsz = images.shape[0]
    if aux_mode == "global":
        g2 = F.avg_pool2d(images, kernel_size=48, stride=48)  # (B, 3, 2, 2)
        g2_flat = g2.permute(0, 2, 3, 1).reshape(bsz, 1, 12)
        return g2_flat.expand(bsz, 16, 12).contiguous()
    elif aux_mode == "local":
        # Generate full 8x8 RGB region mean map first, then group adjacent 2x2 -> 4x4 blocks
        g8 = F.avg_pool2d(images, kernel_size=12, stride=12)  # (B, 3, 8, 8)
        # (B, 3, 4, 2, 4, 2) -> (B, 4, 4, 2, 2, 3) -> (B, 16, 12)
        blocks = g8.view(bsz, 3, 4, 2, 4, 2).permute(0, 2, 4, 3, 5, 1).contiguous()
        return blocks.view(bsz, 16, 12)
    raise ValueError(f"Unknown aux_mode: {aux_mode}")


def _compute_extra_recon_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    """Global RGB mean MAE + reconstructed-image intra-cell layout Relative Error Reduction."""
    preds_f = preds.detach().to(torch.float32).cpu().clamp(0.0, 1.0)
    targets_f = targets.detach().to(torch.float32).cpu().clamp(0.0, 1.0)
    # Global RGB mean MAE (per image 3-channel mean)
    global_rgb_mae = float((preds_f.mean(dim=(2, 3)) - targets_f.mean(dim=(2, 3))).abs().mean().item())
    # Intra-cell layout RER on reconstructed image
    _, pred_lay = compute_local_color_and_layout_targets(preds_f)
    _, tgt_lay = compute_local_color_and_layout_targets(targets_f)
    lay_stats = eval_layout_predictions(pred_lay, tgt_lay)
    return {
        "global_rgb_mae": round(global_rgb_mae, 5),
        "recon_layout_rer": lay_stats["rel_err_reduction"],
        "recon_layout_mae": lay_stats["mae"],
    }


def _train_and_eval_run(
    run_id: str,
    model: nn.Module,
    train_in: torch.Tensor,
    train_eval_in: torch.Tensor,
    eval_in: torch.Tensor,
    train_images: torch.Tensor,
    train_eval_images: torch.Tensor,
    eval_images: torch.Tensor,
    eval_labels: torch.Tensor,
    work_dir: str | Path,
    seed: int = DEFAULT_SEED,
    steps: int = 1000,
    batch_size: int = 32,
    precision: str = "bf16",
    query_encoder: SmolVLMQueryEncoder | None = None,
    aux_mode: str = "none",
    aux_weight: float = 0.25,
    extra_meta: dict[str, Any] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if device is None:
        device = get_device()
    paths = get_project_paths(work_dir)
    run_dir = paths["runs_dir"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    eval_steps = {100, 250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 10000, steps}
    eval_steps = {s for s in eval_steps if s <= steps}

    param_groups = _build_adamw_param_groups(
        model=model,
        base_lr=5e-4,
        query_param=query_encoder.queries if query_encoder is not None else None,
        query_lr=2e-3,
        weight_decay=0.01,
    )
    trainable_params = sum(p.numel() for g in param_groups for p in g["params"])
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: cosine_warmup_lr_lambda(s, warmup_steps=50, total_steps=steps),
    )

    # First 1,000 steps of long schedule match short schedule identically (same seed, same randint prefix)
    batch_schedule = sample_batch_indices(
        num_samples=train_images.shape[0],
        steps=steps,
        batch_size=batch_size,
        seed=seed,
    )

    def _predict_batch(inp: torch.Tensor, a: int, b: int, return_latent: bool = False):
        x = inp[a:b].to(device=device)
        with get_autocast_context(device, precision):
            if query_encoder is not None:
                feats = query_encoder(x)
                pred, z = model(feats)
            elif isinstance(model, Stage89ConvModel):
                pred, z = model(x.to(torch.float32))
            elif isinstance(model, AE16Autoencoder):
                z = model.encode_bottleneck(x.to(torch.float32))
                pred = model.decode_from_bottleneck(z)
            else:
                z = None
                pred = model(x.to(torch.float32))
        return (pred, z) if return_latent else pred

    def _eval_psnr(inp: torch.Tensor, tgt: torch.Tensor) -> float:
        ps = []
        with torch.no_grad():
            for s in range(0, tgt.shape[0], batch_size):
                ps.append(_predict_batch(inp, s, min(s + batch_size, tgt.shape[0])).to(torch.float32).cpu())
        return float(per_image_psnr(torch.cat(ps, dim=0).clamp(0.0, 1.0), tgt).mean().item())

    init_queries_snap = query_encoder.queries.detach().clone().cpu() if query_encoder is not None else None

    reset_peak_memory(device)
    t0 = time.perf_counter()

    model.train()
    if query_encoder is not None:
        query_encoder.train()

    curve: list[dict[str, Any]] = []
    step1_q_grad: float | None = None
    frozen_llm_ok: bool | None = None

    pbar = tqdm(range(1, steps + 1), desc=f"S89 [{run_id}]")
    for step in pbar:
        idx = batch_schedule[step - 1]
        target = train_images[idx].to(device=device, dtype=torch.float32)
        x_b = train_in[idx].to(device=device)

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_context(device, precision):
            if query_encoder is not None:
                feats = query_encoder(x_b)
                pred, z = model(feats)
            elif isinstance(model, Stage89ConvModel):
                pred, z = model(x_b.to(torch.float32))
            else:
                pred = model(x_b.to(torch.float32))
                z = None

            loss = F.mse_loss(pred.to(torch.float32), target)
            if aux_mode in ("global", "local") and z is not None and isinstance(model, Stage89ConvModel):
                aux_pred = model.predict_aux(z)
                aux_tgt = _compute_aux_targets(target, aux_mode)
                aux_loss = F.mse_loss(aux_pred.to(torch.float32), aux_tgt)
                loss = loss + aux_weight * aux_loss

        loss.backward()
        if step == 1 and query_encoder is not None:
            qg = query_encoder.queries.grad
            step1_q_grad = float(qg.norm().item()) if qg is not None else 0.0
            frozen_llm_ok = all(p.grad is None for p in query_encoder.text_model.parameters())

        all_params = [p for g in param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or step == 1 or step == steps:
            pbar.set_postfix(mse=f"{loss.item():.5f}")

        if step in eval_steps:
            model.eval()
            if query_encoder is not None:
                query_encoder.eval()
            tr_p = _eval_psnr(train_eval_in, train_eval_images)
            va_p = _eval_psnr(eval_in, eval_images)
            curve.append({"step": step, "train_psnr": round(tr_p, 4), "val_psnr": round(va_p, 4)})
            model.train()
            if query_encoder is not None:
                query_encoder.train()

    # Final evaluation (aux head is NOT used at eval time)
    model.eval()
    if query_encoder is not None:
        query_encoder.eval()

    preds_list, latents_list = [], []
    with torch.no_grad():
        for s in range(0, eval_images.shape[0], batch_size):
            p_b, z_b = _predict_batch(eval_in, s, min(s + batch_size, eval_images.shape[0]), return_latent=True)
            preds_list.append(p_b.to(torch.float32).cpu())
            if z_b is not None:
                latents_list.append(z_b.to(torch.float32).cpu())

    elapsed = time.perf_counter() - t0
    peak_mem = get_peak_memory_gib(device)

    preds_all = torch.cat(preds_list, dim=0)
    latents_all = torch.cat(latents_list, dim=0) if latents_list else None
    metrics = evaluate_reconstructions(preds_all, eval_images, eval_labels)
    extra_m = _compute_extra_recon_metrics(preds_all, eval_images)
    metrics.update(extra_m)

    q_delta_norm = None
    if query_encoder is not None and init_queries_snap is not None:
        q_delta_norm = float((query_encoder.queries.detach().cpu() - init_queries_snap).norm().item())

    summary = {
        "run_id": run_id,
        "seed": seed,
        "steps": steps,
        "aux_mode": aux_mode,
        "trainable_params": int(trainable_params),
        "elapsed_seconds": round(elapsed, 2),
        "peak_memory_gib": round(peak_mem, 4),
        "step1_query_grad_norm": round(step1_q_grad, 6) if step1_q_grad is not None else None,
        "query_delta_norm": round(q_delta_norm, 6) if q_delta_norm is not None else None,
        "frozen_llm_has_no_grad": frozen_llm_ok,
        "train_eval_psnr": curve[-1]["train_psnr"] if curve else None,
        "curve": curve,
        "extra_meta": extra_meta or {},
        "metrics": {k: v for k, v in metrics.items() if k != "per_image"},
    }
    save_json(run_dir / "summary.json", summary)
    save_json(run_dir / "per_image_metrics.json", metrics["per_image"])
    torch.save(
        {
            "preds": preds_all.to(torch.float16),
            "latents": latents_all.to(torch.float32) if latents_all is not None else None,
        },
        run_dir / "eval_outputs.pt",
    )

    # Save standalone decoder weights (excluding aux_head) + queries
    ckpt = {
        "run_id": run_id,
        "seed": seed,
        "model_state_dict": model.state_dict(),
    }
    if query_encoder is not None:
        ckpt["queries"] = query_encoder.queries.detach().cpu()
    torch.save(ckpt, run_dir / "checkpoint.pt")
    return summary


def _print_compact_table(title: str, results: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    print("| Run | Steps | Train | Val | 16×16 | MAE | GlobalRGB MAE | Layout RER | Mismatch Δ | Cyc Win | 5× Win | Color Win | Time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in results:
        m = s["metrics"]
        print(
            f"| {s['run_id']} | {s['steps']} | {s['train_eval_psnr']:.2f} | {m['psnr_mean']:.2f} "
            f"| {m['lowfreq_psnr_16_mean']:.2f} | {m['rgb_mae_mean']:.3f} | {m['global_rgb_mae']:.4f} "
            f"| {100.0 * m['recon_layout_rer']:.1f}% | {m['mismatch_margin_mean']:+.2f} "
            f"| {100.0 * m['win_rate']:.1f}% | {100.0 * m['derangement_5x_win_rate_mean']:.1f}% "
            f"| {100.0 * m['color_match_win_rate']:.1f}% | {s['elapsed_seconds']:.1f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 8-9 experiments.")
    parser.add_argument("cmd", choices=["8a", "8b", "8c", "8d", "9b", "compare"])
    parser.add_argument("--work-dir", type=str, default="artifacts")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--proj", type=str, default="P0", choices=["P0", "P1", "P2", "P3", "P4"])
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--include-v16-wide", action="store_true")
    parser.add_argument("--vit-layer", type=str, default="", help="Optional Stage 8D best ViT layer, e.g. E3 or E6")
    parser.add_argument("--q-modes", nargs="*", default=["global", "local"], help="Sub-modes for 9b: base global local")
    parser.add_argument("--runs", nargs="*", default=None, help="Run IDs for compare.")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = get_device(args.device)
    paths = get_project_paths(args.work_dir)
    splits = load_stl10_splits(paths["cache_dir"])
    vision_cache = load_vision_features(paths["cache_dir"])

    train_images = images_uint8_to_float(splits["train_images"])
    train_labels = splits["train_labels"]
    tr_eval_idx = _get_fixed_train_eval_indices(train_labels, per_class=50)
    train_eval_images = train_images[tr_eval_idx]
    val_images = images_uint8_to_float(splits["val_images"])
    val_labels = splits["val_labels"]

    v16_tr = pool_vision_features_2x2(vision_cache["train_vision_features"].to(torch.float32))
    v16_va = pool_vision_features_2x2(vision_cache["val_vision_features"].to(torch.float32))
    v16_tr_mean = v16_tr.reshape(-1, VLM_HIDDEN_SIZE).mean(dim=0)
    v16_tr_std = v16_tr.reshape(-1, VLM_HIDDEN_SIZE).std(dim=0, unbiased=False).clamp_min(1e-6)

    if args.cmd == "8a":
        results = []
        for p_type in ("P0", "P1", "P2", "P3", "P4"):
            model = Stage89ConvModel(
                proj_type=p_type,
                num_tokens=16,
                bottleneck_dim=64,
                train_mean=v16_tr_mean if p_type == "P4" else None,
                train_std=v16_tr_std if p_type == "P4" else None,
                seed_for_shared_init=args.seed,
            ).to(device)
            res = _train_and_eval_run(
                run_id=f"s8a_v16_{p_type}_s{args.seed}",
                model=model,
                train_in=v16_tr,
                train_eval_in=v16_tr[tr_eval_idx],
                eval_in=v16_va,
                train_images=train_images,
                train_eval_images=train_eval_images,
                eval_images=val_images,
                eval_labels=val_labels,
                work_dir=args.work_dir,
                seed=args.seed,
                steps=1000,
                precision=args.precision,
                device=device,
            )
            results.append(res)
        _print_compact_table("Stage 8A: V16 Projection Ablation (P0-P4, 1000 steps)", results)
        save_json(paths["outputs_dir"] / f"stage8a_s{args.seed}.json", {"results": results})

    elif args.cmd == "8b":
        # 4,000-step long schedule: AE16, V16-P0 (or --proj), H16-P0 (or --proj)
        steps_long = args.steps if args.steps > 1000 else 4000
        model_source = resolve_model_source(paths["model_dir"])
        himg_out, _ = extract_and_cache_llm_image_positions(
            vision_cache=vision_cache,
            model_source=model_source,
            cache_dir=paths["cache_dir"],
            device=device,
            precision=args.precision,
        )
        h16_tr = pool_vision_features_2x2(himg_out["train"].to(torch.float32))
        h16_va = pool_vision_features_2x2(himg_out["val"].to(torch.float32))
        h16_tr_mean = h16_tr.reshape(-1, VLM_HIDDEN_SIZE).mean(dim=0)
        h16_tr_std = h16_tr.reshape(-1, VLM_HIDDEN_SIZE).std(dim=0, unbiased=False).clamp_min(1e-6)

        results = []
        # 1. AE16 4k
        seed_everything(args.seed)
        ae_model = AE16Autoencoder(bottleneck_dim=64).to(device)
        results.append(
            _train_and_eval_run(
                run_id=f"s8b_ae16_st{steps_long}_s{args.seed}",
                model=ae_model,
                train_in=train_images,
                train_eval_in=train_eval_images,
                eval_in=val_images,
                train_images=train_images,
                train_eval_images=train_eval_images,
                eval_images=val_images,
                eval_labels=val_labels,
                work_dir=args.work_dir,
                seed=args.seed,
                steps=steps_long,
                precision=args.precision,
                device=device,
            )
        )
        # 2. V16 4k
        v_model = Stage89ConvModel(
            proj_type=args.proj,
            num_tokens=16,
            bottleneck_dim=64,
            train_mean=v16_tr_mean if args.proj == "P4" else None,
            train_std=v16_tr_std if args.proj == "P4" else None,
            seed_for_shared_init=args.seed,
        ).to(device)
        results.append(
            _train_and_eval_run(
                run_id=f"s8b_v16_{args.proj}_st{steps_long}_s{args.seed}",
                model=v_model,
                train_in=v16_tr,
                train_eval_in=v16_tr[tr_eval_idx],
                eval_in=v16_va,
                train_images=train_images,
                train_eval_images=train_eval_images,
                eval_images=val_images,
                eval_labels=val_labels,
                work_dir=args.work_dir,
                seed=args.seed,
                steps=steps_long,
                precision=args.precision,
                device=device,
            )
        )
        # 3. H16 4k
        h_model = Stage89ConvModel(
            proj_type=args.proj,
            num_tokens=16,
            bottleneck_dim=64,
            train_mean=h16_tr_mean if args.proj == "P4" else None,
            train_std=h16_tr_std if args.proj == "P4" else None,
            seed_for_shared_init=args.seed,
        ).to(device)
        results.append(
            _train_and_eval_run(
                run_id=f"s8b_h16_{args.proj}_st{steps_long}_s{args.seed}",
                model=h_model,
                train_in=h16_tr,
                train_eval_in=h16_tr[tr_eval_idx],
                eval_in=h16_va,
                train_images=train_images,
                train_eval_images=train_eval_images,
                eval_images=val_images,
                eval_labels=val_labels,
                work_dir=args.work_dir,
                seed=args.seed,
                steps=steps_long,
                precision=args.precision,
                device=device,
            )
        )
        _print_compact_table(f"Stage 8B: Long Schedule ({steps_long} steps, {args.proj})", results)
        for r in results:
            print(f"Curve [{r['run_id']}]:", r["curve"])
        save_json(paths["outputs_dir"] / f"stage8b_{args.proj}_st{steps_long}_s{args.seed}.json", {"results": results})

    elif args.cmd == "8c":
        v64_tr = vision_cache["train_vision_features"].to(torch.float32)
        v64_va = vision_cache["val_vision_features"].to(torch.float32)
        results = []
        configs = [
            ("v64_narrow", 64, 16, v64_tr, v64_va),
            ("v64_wide", 64, 64, v64_tr, v64_va),
        ]
        if args.include_v16_wide:
            configs.append(("v16_wide", 16, 256, v16_tr, v16_va))

        for name, n_tok, b_dim, x_tr, x_va in configs:
            m_tr_mean = x_tr.reshape(-1, VLM_HIDDEN_SIZE).mean(dim=0)
            m_tr_std = x_tr.reshape(-1, VLM_HIDDEN_SIZE).std(dim=0, unbiased=False).clamp_min(1e-6)
            model = Stage89ConvModel(
                proj_type=args.proj,
                num_tokens=n_tok,
                bottleneck_dim=b_dim,
                train_mean=m_tr_mean if args.proj == "P4" else None,
                train_std=m_tr_std if args.proj == "P4" else None,
                seed_for_shared_init=args.seed,
            ).to(device)
            results.append(
                _train_and_eval_run(
                    run_id=f"s8c_{name}_{args.proj}_s{args.seed}",
                    model=model,
                    train_in=x_tr,
                    train_eval_in=x_tr[tr_eval_idx],
                    eval_in=x_va,
                    train_images=train_images,
                    train_eval_images=train_eval_images,
                    eval_images=val_images,
                    eval_labels=val_labels,
                    work_dir=args.work_dir,
                    seed=args.seed,
                    steps=1000,
                    precision=args.precision,
                    device=device,
                )
            )
        _print_compact_table(f"Stage 8C: Spatial Grid & Channel Capacity ({args.proj}, 1000 steps)", results)
        save_json(paths["outputs_dir"] / f"stage8c_{args.proj}_s{args.seed}.json", {"results": results})

    elif args.cmd == "8d":
        results = []
        pca_cache = torch.load(paths["cache_dir"] / "cpre_pca576.pt", map_location="cpu", weights_only=False)
        pca16_tr = pool_vision_features_2x2(pca_cache["train"].to(torch.float32))
        pca16_va = pool_vision_features_2x2(pca_cache["val"].to(torch.float32))
        pca_mean = pca16_tr.reshape(-1, VLM_HIDDEN_SIZE).mean(dim=0)
        pca_std = pca16_tr.reshape(-1, VLM_HIDDEN_SIZE).std(dim=0, unbiased=False).clamp_min(1e-6)
        m_pca = Stage89ConvModel(
            proj_type=args.proj,
            num_tokens=16,
            bottleneck_dim=64,
            train_mean=pca_mean if args.proj == "P4" else None,
            train_std=pca_std if args.proj == "P4" else None,
            seed_for_shared_init=args.seed,
        ).to(device)
        results.append(
            _train_and_eval_run(
                run_id=f"s8d_pca16_{args.proj}_s{args.seed}",
                model=m_pca,
                train_in=pca16_tr,
                train_eval_in=pca16_tr[tr_eval_idx],
                eval_in=pca16_va,
                train_images=train_images,
                train_eval_images=train_eval_images,
                eval_images=val_images,
                eval_labels=val_labels,
                work_dir=args.work_dir,
                seed=args.seed,
                steps=1000,
                precision=args.precision,
                device=device,
            )
        )

        # Optional paired ViTBest-16 & VoutAvg-16 (fit PCA 768->576 on train)
        if args.vit_layer:
            vit_cache = torch.load(paths["cache_dir"] / "vit_8x8_768.pt", map_location="cpu", weights_only=False)
            for layer_name, tag in ((args.vit_layer, f"vit{args.vit_layer.lower()}"), ("Vout-Avg", "voutavg")):
                x_tr_768 = vit_cache[layer_name]["train"].to(torch.float32)  # (4000, 64, 768)
                x_va_768 = vit_cache[layer_name]["val"].to(torch.float32)
                flat = x_tr_768.reshape(-1, 768).to(device)
                mu = flat.mean(dim=0, keepdim=True)
                torch.manual_seed(1717)
                _, _, V = torch.pca_lowrank(flat - mu, q=576, center=False, niter=4)
                basis = V[:, :576].cpu()
                mu_cpu = mu.squeeze(0).cpu()
                z_tr = pool_vision_features_2x2((x_tr_768 - mu_cpu) @ basis)
                z_va = pool_vision_features_2x2((x_va_768 - mu_cpu) @ basis)
                zm = z_tr.reshape(-1, 576).mean(dim=0)
                zs = z_tr.reshape(-1, 576).std(dim=0, unbiased=False).clamp_min(1e-6)
                mod = Stage89ConvModel(
                    proj_type=args.proj,
                    num_tokens=16,
                    bottleneck_dim=64,
                    train_mean=zm if args.proj == "P4" else None,
                    train_std=zs if args.proj == "P4" else None,
                    seed_for_shared_init=args.seed,
                ).to(device)
                results.append(
                    _train_and_eval_run(
                        run_id=f"s8d_{tag}16_{args.proj}_s{args.seed}",
                        model=mod,
                        train_in=z_tr,
                        train_eval_in=z_tr[tr_eval_idx],
                        eval_in=z_va,
                        train_images=train_images,
                        train_eval_images=train_eval_images,
                        eval_images=val_images,
                        eval_labels=val_labels,
                        work_dir=args.work_dir,
                        seed=args.seed,
                        steps=1000,
                        precision=args.precision,
                        device=device,
                    )
                )
        _print_compact_table(f"Stage 8D: Full 96x96 Verification of Stage 7 ({args.proj})", results)
        save_json(paths["outputs_dir"] / f"stage8d_{args.proj}_s{args.seed}.json", {"results": results})

    elif args.cmd == "9b":
        model_source = resolve_model_source(paths["model_dir"])
        vlm_model, processor = load_smolvlm_and_processor(model_source, device=device, precision=args.precision)
        vis_tr = vision_cache["train_vision_features"]
        vis_va = vision_cache["val_vision_features"]

        # If P4 is requested for Q16, fit channel stats on initial Query outputs over train (frozen)
        q_init_mean = q_init_std = None
        if args.proj == "P4":
            tmp_q = SmolVLMQueryEncoder(vlm_model, processor, num_queries=16, trainable_queries=False).to(device)
            tmp_q.eval()
            chunks = []
            with torch.no_grad():
                for s in range(0, vis_tr.shape[0], 32):
                    chunks.append(tmp_q(vis_tr[s : s + 32].to(device)).cpu())
            q0_all = torch.cat(chunks, dim=0)
            q_init_mean = q0_all.reshape(-1, VLM_HIDDEN_SIZE).mean(dim=0)
            q_init_std = q0_all.reshape(-1, VLM_HIDDEN_SIZE).std(dim=0, unbiased=False).clamp_min(1e-6)

        results = []
        for qm in args.q_modes:
            aux_mode = "none" if qm == "base" else qm
            q_enc = SmolVLMQueryEncoder(vlm_model, processor, num_queries=16, trainable_queries=True).to(device)
            mod = Stage89ConvModel(
                proj_type=args.proj,
                num_tokens=16,
                bottleneck_dim=64,
                train_mean=q_init_mean,
                train_std=q_init_std,
                aux_mode=aux_mode,
                seed_for_shared_init=args.seed,
            ).to(device)
            st_tag = f"_st{args.steps}" if args.steps != 1000 else ""
            res = _train_and_eval_run(
                run_id=f"s9b_q_{qm}_{args.proj}{st_tag}_s{args.seed}",
                model=mod,
                train_in=vis_tr,
                train_eval_in=vis_tr[tr_eval_idx],
                eval_in=vis_va,
                train_images=train_images,
                train_eval_images=train_eval_images,
                eval_images=val_images,
                eval_labels=val_labels,
                work_dir=args.work_dir,
                seed=args.seed,
                steps=args.steps,
                precision=args.precision,
                query_encoder=q_enc,
                aux_mode=aux_mode,
                aux_weight=0.25,
                device=device,
            )
            results.append(res)
        _print_compact_table(f"Stage 9B: Q16 Spatial vs Global Supervision ({args.proj}, {args.steps} steps)", results)
        save_json(paths["outputs_dir"] / f"stage9b_{args.proj}_st{args.steps}_s{args.seed}.json", {"results": results})

    elif args.cmd == "compare":
        if not args.runs or len(args.runs) < 2:
            raise ValueError("Pass --runs <anchor> <other1> [<other2> ...] for paired bootstrap comparison.")
        labels_np = val_labels.numpy()
        anchor = args.runs[0]
        a_pi = load_json(paths["runs_dir"] / anchor / "per_image_metrics.json")
        a_sum = load_json(paths["runs_dir"] / anchor / "summary.json")
        print(f"Paired class-stratified bootstrap 95% CI vs {anchor}:")
        for other in args.runs[1:]:
            b_pi = load_json(paths["runs_dir"] / other / "per_image_metrics.json")
            b_sum = load_json(paths["runs_dir"] / other / "summary.json")
            ci = stratified_paired_bootstrap_ci(
                np.array(b_pi["psnr"]),
                np.array(a_pi["psnr"]),
                labels_np,
                n_resamples=BOOTSTRAP_RESAMPLES,
            )
            cm_diff = 100.0 * (b_sum["metrics"]["color_match_win_rate"] - a_sum["metrics"]["color_match_win_rate"])
            print(
                f"  {other} - {anchor}: {ci['mean_diff']:+.3f} dB "
                f"95% CI [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}] | ColorWin diff: {cm_diff:+.1f} pp"
            )


if __name__ == "__main__":
    main()
