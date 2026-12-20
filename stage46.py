#!/usr/bin/env python3
"""Stage 4-6 Experiment Suite (SmolVLM_STL10_下一轮实验方案_阶段4至6.md).

Groups:
  r8          R8-Bilinear reference + R8-CNN (8x8 RGB -> 1x1 conv -> 8x8 CNN)
  ae16        AE16 (96x96 -> small CNN encoder -> 64x4x4 -> 4x4 CNN)
  v16         V16 (Post-Connector 64x576 -> 2x2 pool -> 16x64 -> 4x4 CNN)
  h16         H16 (LLM 30-layer 64 image positions -> 2x2 pool -> 16x64 -> 4x4 CNN)
  q16         Q16 (16 trainable queries -> 16x64 -> 4x4 CNN)
  q16_mix     Q16-Mix (Q16 + identity-init Linear 1024->1024 -> 4x4 CNN)
  q16_local   Q16-Local (Q16 + param-matched residual per-token MLP 64->8128->64)
  v16_mix     V16-Mix (V16 + identity-init Linear 1024->1024 -> 4x4 CNN)
  v64_narrow  V64-Narrow (8x8x16 = 1,024 scalars -> 8x8 CNN)
  v64_wide    V64-Wide (8x8x64 = 4,096 scalars -> 8x8 CNN)
  compare     Main table, bootstrap 95% CIs, standalone latent check, & 3/class grid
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

from vlm_recon.config import (
    BOOTSTRAP_RESAMPLES,
    DEFAULT_SEED,
    NUM_CLASSES,
    VLM_HIDDEN_SIZE,
    get_project_paths,
)
from vlm_recon.data import images_uint8_to_float, load_stl10_splits, sample_batch_indices
from vlm_recon.metrics import (
    evaluate_reconstructions,
    per_image_psnr,
    stratified_paired_bootstrap_ci,
)
from vlm_recon.stage46_models import (
    AE16Autoencoder,
    MixedSpatialConvDecoder,
    R8CNNDecoder,
)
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
from vlm_recon.viz import save_comparison_grid
from vlm_recon.vlm import (
    SmolVLMQueryEncoder,
    extract_and_cache_llm_image_positions,
    load_smolvlm_and_processor,
    load_vision_features,
    pool_vision_features_2x2,
    resolve_model_source,
)


def _get_fixed_train_eval_indices(train_labels: torch.Tensor, per_class: int = 50) -> torch.Tensor:
    """Fixed 500 train samples (first 50 per class in deterministic train split order)."""
    labels_np = train_labels.cpu().numpy()
    idx_list: list[int] = []
    for cls in range(NUM_CLASSES):
        matches = np.where(labels_np == cls)[0][:per_class]
        idx_list.extend(matches.tolist())
    return torch.tensor(idx_list, dtype=torch.long)


def _build_adamw_param_groups(
    model: nn.Module,
    base_lr: float,
    query_param: nn.Parameter | None = None,
    query_lr: float = 2e-3,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Weight decay 0.01 on >=2D weights; NO decay on biases, norm params, or Query."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "lr": base_lr, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": base_lr, "weight_decay": 0.0})
    if query_param is not None and query_param.requires_grad:
        groups.append({"params": [query_param], "lr": query_lr, "weight_decay": 0.0})
    return groups


def _eval_psnr_only(
    predict_fn,
    images: torch.Tensor,
    batch_size: int = 32,
) -> float:
    preds_list: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            end = min(start + batch_size, images.shape[0])
            preds_list.append(predict_fn(start, end).to(torch.float32).cpu())
    preds = torch.cat(preds_list, dim=0).clamp(0.0, 1.0)
    return float(per_image_psnr(preds, images).mean().item())


def run_r8_bilinear(work_dir: str | Path, eval_split: str = "val") -> dict[str, Any]:
    paths = get_project_paths(work_dir)
    splits = load_stl10_splits(paths["cache_dir"])
    train_images = images_uint8_to_float(splits["train_images"])
    train_labels = splits["train_labels"]
    train_eval_idx = _get_fixed_train_eval_indices(train_labels)
    train_eval_imgs = train_images[train_eval_idx]

    eval_images = images_uint8_to_float(splits[f"{eval_split}_images"])
    eval_labels = splits[f"{eval_split}_labels"]

    def _up(imgs: torch.Tensor) -> torch.Tensor:
        down = F.interpolate(imgs, size=(8, 8), mode="area")
        return F.interpolate(down, size=(96, 96), mode="bilinear", align_corners=False)

    train_preds = _up(train_eval_imgs)
    eval_preds = _up(eval_images)
    train_psnr = float(per_image_psnr(train_preds, train_eval_imgs).mean().item())
    metrics = evaluate_reconstructions(eval_preds, eval_images, eval_labels)

    run_dir = paths["runs_dir"] / "s46_r8_bilinear"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": "s46_r8_bilinear",
        "group": "R8-Bilinear",
        "seed": None,
        "trainable_params": 0,
        "elapsed_seconds": 0.0,
        "peak_memory_gib": 0.0,
        "train_eval_psnr": round(train_psnr, 4),
        "metrics": {k: v for k, v in metrics.items() if k != "per_image"},
    }
    save_json(run_dir / "summary.json", summary)
    save_json(run_dir / "per_image_metrics.json", metrics["per_image"])
    torch.save({"preds": eval_preds.to(torch.float16)}, run_dir / "eval_outputs.pt")
    return summary


def run_stage46_group(
    group: str,
    work_dir: str | Path = "artifacts",
    seed: int = DEFAULT_SEED,
    steps: int = 1000,
    batch_size: int = 32,
    layer_index: int = -1,
    precision: str = "bf16",
    eval_split: str = "val",
    device: torch.device | None = None,
) -> dict[str, Any]:
    if device is None:
        device = get_device()

    paths = get_project_paths(work_dir)
    splits = load_stl10_splits(paths["cache_dir"])
    vision_cache = load_vision_features(paths["cache_dir"])

    train_images = images_uint8_to_float(splits["train_images"])
    train_labels = splits["train_labels"]
    train_eval_idx = _get_fixed_train_eval_indices(train_labels, per_class=50)
    train_eval_images = train_images[train_eval_idx]

    eval_images = images_uint8_to_float(splits[f"{eval_split}_images"])
    eval_labels = splits[f"{eval_split}_labels"]

    layer_suffix = f"_L{layer_index}" if (group == "h16" and layer_index > 0) else ""
    steps_suffix = f"_st{steps}" if steps != 1000 else ""
    run_id = f"s46_{group}{layer_suffix}{steps_suffix}_s{seed}"
    run_dir = paths["runs_dir"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Eval milestones per Section 2 & 4.3
    if steps >= 4000:
        eval_steps = {100, 250, 500, 1000, 2000, 4000, steps}
    else:
        eval_steps = {100, 250, 500, 1000, steps}
    eval_steps = {s for s in eval_steps if s <= steps}

    seed_everything(seed)
    model_source = resolve_model_source(paths["model_dir"])

    query_encoder: SmolVLMQueryEncoder | None = None
    extra_meta: dict[str, Any] = {}
    tensor_source = ""

    # Prepare group-specific inputs & model
    if group == "r8_cnn":
        tensor_source = "rgb_area_8x8x3"
        train_in = F.interpolate(train_images, size=(8, 8), mode="area")
        train_eval_in = train_in[train_eval_idx]
        eval_in = F.interpolate(eval_images, size=(8, 8), mode="area")
        model: nn.Module = R8CNNDecoder(bottleneck_dim=64).to(device)

    elif group == "ae16":
        tensor_source = "rgb_96x96x3"
        train_in = train_images
        train_eval_in = train_eval_images
        eval_in = eval_images
        model = AE16Autoencoder(bottleneck_dim=64).to(device)

    elif group in ("v16", "v16_mix"):
        tensor_source = "post_connector_64x576_pool2x2"
        train_in = pool_vision_features_2x2(vision_cache["train_vision_features"].to(torch.float32))
        train_eval_in = train_in[train_eval_idx]
        eval_in = pool_vision_features_2x2(vision_cache[f"{eval_split}_vision_features"].to(torch.float32))
        mix_type = "global" if group == "v16_mix" else "none"
        model = MixedSpatialConvDecoder(num_tokens=16, bottleneck_dim=64, mix_type=mix_type).to(device)

    elif group in ("v64_narrow", "v64_wide"):
        bdim = 16 if group == "v64_narrow" else 64
        tensor_source = f"post_connector_64x576_bdim{bdim}"
        train_in = vision_cache["train_vision_features"].to(torch.float32)
        train_eval_in = train_in[train_eval_idx]
        eval_in = vision_cache[f"{eval_split}_vision_features"].to(torch.float32)
        model = MixedSpatialConvDecoder(num_tokens=64, bottleneck_dim=bdim, mix_type="none").to(device)

    elif group == "h16":
        tensor_source = f"llm_image_positions_64x576_L{layer_index if layer_index > 0 else 30}_pool2x2"
        llm_img_out, h16_meta = extract_and_cache_llm_image_positions(
            vision_cache=vision_cache,
            model_source=model_source,
            cache_dir=paths["cache_dir"],
            device=device,
            num_queries=16,
            layer_index=layer_index,
            precision=precision,
            batch_size=batch_size,
        )
        extra_meta["h16_cache"] = h16_meta
        train_in = pool_vision_features_2x2(llm_img_out["train"].to(torch.float32))
        train_eval_in = train_in[train_eval_idx]
        eval_in = pool_vision_features_2x2(llm_img_out[eval_split].to(torch.float32))
        model = MixedSpatialConvDecoder(num_tokens=16, bottleneck_dim=64, mix_type="none").to(device)

    elif group in ("q16", "q16_mix", "q16_local"):
        tensor_source = "llm_last_16_trainable_queries_576"
        train_in = vision_cache["train_vision_features"]
        train_eval_in = train_in[train_eval_idx]
        eval_in = vision_cache[f"{eval_split}_vision_features"]
        vlm_model, processor = load_smolvlm_and_processor(
            model_source, device=device, precision=precision
        )
        query_encoder = SmolVLMQueryEncoder(
            vlm_model=vlm_model,
            processor=processor,
            num_queries=16,
            trainable_queries=True,
            layer_index=-1,
        ).to(device)
        mix_type = {"q16": "none", "q16_mix": "global", "q16_local": "local"}[group]
        # Re-seed right before building decoder so Q16 / Q16-Mix / V16 / H16 share exact decoder init
        seed_everything(seed)
        model = MixedSpatialConvDecoder(num_tokens=16, bottleneck_dim=64, mix_type=mix_type).to(device)
    else:
        raise ValueError(f"Unknown stage46 group: {group}")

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

    batch_schedule = sample_batch_indices(
        num_samples=train_images.shape[0],
        steps=steps,
        batch_size=batch_size,
        seed=seed,
    )

    def _predict_batch(inp_tensor: torch.Tensor, start: int, end: int, return_latent: bool = False):
        x = inp_tensor[start:end].to(device=device)
        with get_autocast_context(device, precision):
            if query_encoder is not None:
                q_out = query_encoder(x)
                z = model.encode_bottleneck(q_out)
                pred = model.decode_from_bottleneck(z)
            elif isinstance(model, MixedSpatialConvDecoder):
                z = model.encode_bottleneck(x.to(torch.float32))
                pred = model.decode_from_bottleneck(z)
            elif isinstance(model, AE16Autoencoder):
                z = model.encode_bottleneck(x.to(torch.float32))
                pred = model.decode_from_bottleneck(z)
            else:
                z = None
                pred = model(x.to(torch.float32))
        if return_latent:
            return pred, z
        return pred

    reset_peak_memory(device)
    t_start = time.perf_counter()

    model.train()
    if query_encoder is not None:
        query_encoder.train()

    curve: list[dict[str, Any]] = []
    step1_query_grad_norm: float | None = None
    frozen_llm_has_no_grad: bool | None = None

    pbar = tqdm(range(1, steps + 1), desc=f"S46 [{run_id}]")
    for step in pbar:
        idx = batch_schedule[step - 1]
        target = train_images[idx].to(device=device, dtype=torch.float32)
        x_b = train_in[idx].to(device=device)

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_context(device, precision):
            if query_encoder is not None:
                feats = query_encoder(x_b)
                pred = model(feats)
            else:
                pred = model(x_b.to(torch.float32))
            loss = F.mse_loss(pred.to(torch.float32), target)

        loss.backward()
        if step == 1 and query_encoder is not None:
            q_grad = query_encoder.queries.grad
            step1_query_grad_norm = float(q_grad.norm().item()) if q_grad is not None else 0.0
            frozen_llm_has_no_grad = all(
                p.grad is None for p in query_encoder.text_model.parameters()
            )

        all_params = [p for g in param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step % 50 == 0 or step == 1 or step == steps:
            pbar.set_postfix(mse=f"{loss.item():.5f}")

        if step in eval_steps:
            model.eval()
            if query_encoder is not None:
                query_encoder.eval()
            tr_psnr = _eval_psnr_only(lambda a, b: _predict_batch(train_eval_in, a, b), train_eval_images, batch_size)
            va_psnr = _eval_psnr_only(lambda a, b: _predict_batch(eval_in, a, b), eval_images, batch_size)
            curve.append({"step": step, "train_psnr": round(tr_psnr, 4), "val_psnr": round(va_psnr, 4)})
            model.train()
            if query_encoder is not None:
                query_encoder.train()

    # Final full evaluation at last step
    model.eval()
    if query_encoder is not None:
        query_encoder.eval()

    preds_list: list[torch.Tensor] = []
    latents_list: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, eval_images.shape[0], batch_size):
            end = min(start + batch_size, eval_images.shape[0])
            pred_b, z_b = _predict_batch(eval_in, start, end, return_latent=True)
            preds_list.append(pred_b.to(torch.float32).cpu())
            if z_b is not None:
                latents_list.append(z_b.to(torch.float32).cpu())

    elapsed_seconds = time.perf_counter() - t_start
    peak_mem_gib = get_peak_memory_gib(device)

    preds_all = torch.cat(preds_list, dim=0)
    latents_all = torch.cat(latents_list, dim=0) if latents_list else None
    metrics = evaluate_reconstructions(preds_all, eval_images, eval_labels)
    final_train_psnr = curve[-1]["train_psnr"] if curve else None

    summary = {
        "run_id": run_id,
        "group": group,
        "tensor_source": tensor_source,
        "seed": seed,
        "steps": steps,
        "trainable_params": int(trainable_params),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "peak_memory_gib": round(peak_mem_gib, 4),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "step1_query_grad_norm": round(step1_query_grad_norm, 6) if step1_query_grad_norm is not None else None,
        "frozen_llm_has_no_grad": frozen_llm_has_no_grad,
        "train_eval_psnr": final_train_psnr,
        "curve": curve,
        "extra_meta": extra_meta,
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

    ckpt: dict[str, Any] = {
        "group": group,
        "seed": seed,
        "model_state_dict": model.state_dict(),
    }
    if query_encoder is not None:
        ckpt["queries"] = query_encoder.queries.detach().cpu()
    torch.save(ckpt, run_dir / "checkpoint.pt")
    return summary


@torch.no_grad()
def verify_standalone_latent_decoding(
    run_id: str,
    work_dir: str | Path = "artifacts",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Delivery check #4: unload VLM completely, decode saved 16x64 latents with decoder only."""
    if device is None:
        device = get_device()
    paths = get_project_paths(work_dir)
    run_dir = paths["runs_dir"] / run_id
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    eval_out = torch.load(run_dir / "eval_outputs.pt", map_location="cpu", weights_only=False)
    group = ckpt["group"]
    latents = eval_out["latents"]
    saved_preds = eval_out["preds"].to(torch.float32)

    mix_type = {"q16": "none", "q16_mix": "global", "q16_local": "local", "v16": "none", "h16": "none"}[group]
    decoder = MixedSpatialConvDecoder(num_tokens=16, bottleneck_dim=64, mix_type=mix_type).to(device)
    decoder.load_state_dict(ckpt["model_state_dict"])
    decoder.eval()

    repro_list = []
    for start in range(0, latents.shape[0], 32):
        z = latents[start : start + 32].to(device=device, dtype=torch.float32)
        repro_list.append(decoder.decode_from_bottleneck(z).cpu())
    repro_preds = torch.cat(repro_list, dim=0)

    splits = load_stl10_splits(paths["cache_dir"])
    val_images = images_uint8_to_float(splits["val_images"])
    repro_psnr = float(per_image_psnr(repro_preds, val_images).mean().item())
    saved_psnr = float(per_image_psnr(saved_preds, val_images).mean().item())
    max_abs_diff = float((repro_preds - saved_preds).abs().max().item())

    res = {
        "run_id": run_id,
        "latent_shape": list(latents.shape),
        "saved_psnr": round(saved_psnr, 4),
        "standalone_decoder_psnr": round(repro_psnr, 4),
        "max_abs_diff": round(max_abs_diff, 6),
        "verified": abs(repro_psnr - saved_psnr) < 0.02,
    }
    return res


def run_compare(work_dir: str | Path, seed: int = DEFAULT_SEED, eval_split: str = "val") -> None:
    paths = get_project_paths(work_dir)
    run_ids = [
        "s46_r8_bilinear",
        f"s46_r8_cnn_s{seed}",
        f"s46_ae16_s{seed}",
        f"s46_v16_s{seed}",
        f"s46_h16_s{seed}",
        f"s46_q16_s{seed}",
        f"s46_q16_mix_s{seed}",
    ]
    available = [rid for rid in run_ids if (paths["runs_dir"] / rid / "summary.json").exists()]
    if not available:
        raise FileNotFoundError("No Stage 4-6 run summaries found.")

    summaries = {rid: load_json(paths["runs_dir"] / rid / "summary.json") for rid in available}
    per_img = {rid: load_json(paths["runs_dir"] / rid / "per_image_metrics.json") for rid in available}

    print("| Group | Seed | Train PSNR | Val PSNR | 16×16 PSNR | MAE | Mismatch Diff | Cyclic Win | 5× Derang Win | Color-Match Win | Time (s) | Params |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rid in available:
        s = summaries[rid]
        m = s["metrics"]
        seed_str = str(s["seed"]) if s["seed"] is not None else "—"
        tr_str = f"{s['train_eval_psnr']:.2f}" if s.get("train_eval_psnr") is not None else "—"
        print(
            f"| {s['group']} | {seed_str} | {tr_str} | {m['psnr_mean']:.2f} "
            f"| {m['lowfreq_psnr_16_mean']:.2f} | {m['rgb_mae_mean']:.3f} "
            f"| {m['mismatch_margin_mean']:+.2f} | {100.0*m['win_rate']:.1f}% "
            f"| {100.0*m['derangement_5x_win_rate_mean']:.1f}% "
            f"| {100.0*m['color_match_win_rate']:.1f}% "
            f"| {s['elapsed_seconds']:.1f} | {s['trainable_params']:,} |"
        )

    splits = load_stl10_splits(paths["cache_dir"])
    eval_images = images_uint8_to_float(splits[f"{eval_split}_images"])
    eval_labels = splits[f"{eval_split}_labels"]
    labels_np = eval_labels.numpy()

    pairs = [
        (f"s46_h16_s{seed}", f"s46_v16_s{seed}", "H16 - V16"),
        (f"s46_q16_s{seed}", f"s46_h16_s{seed}", "Q16 - H16"),
        (f"s46_q16_mix_s{seed}", f"s46_q16_s{seed}", "Q16-Mix - Q16"),
        (f"s46_q16_mix_s{seed}", f"s46_v16_s{seed}", "Q16-Mix - V16"),
        (f"s46_r8_cnn_s{seed}", "s46_r8_bilinear", "R8-CNN - R8-Bilinear"),
    ]
    boot_report: dict[str, Any] = {}
    print("\nPaired class-stratified bootstrap 95% CI (4,000 resamples):")
    for a, b, label in pairs:
        if a in per_img and b in per_img:
            ci = stratified_paired_bootstrap_ci(
                np.array(per_img[a]["psnr"]),
                np.array(per_img[b]["psnr"]),
                labels_np,
                n_resamples=BOOTSTRAP_RESAMPLES,
            )
            boot_report[label] = ci
            print(f"  {label}: {ci['mean_diff']:+.3f} dB  95% CI [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}]")

    # Standalone latent verification for Q16 and Q16-Mix
    standalone_checks = {}
    for rid in (f"s46_q16_s{seed}", f"s46_q16_mix_s{seed}"):
        if rid in available:
            standalone_checks[rid] = verify_standalone_latent_decoding(rid, work_dir=work_dir)
    if standalone_checks:
        print("\nStandalone latent decoding check (VLM unloaded):")
        print(json.dumps(standalone_checks, indent=2))

    # Save 3-images-per-class grid (30 rows)
    class_names = splits.get("class_names", [str(i) for i in range(NUM_CLASSES)])
    grid_indices: list[int] = []
    row_labels: list[str] = []
    for cls in range(NUM_CLASSES):
        matches = np.where(labels_np == cls)[0][:3]
        for k, m_idx in enumerate(matches):
            grid_indices.append(int(m_idx))
            row_labels.append(f"{cls}:{class_names[cls]} #{k+1}")

    cols: list[tuple[str, torch.Tensor]] = [("Input", eval_images)]
    for rid in available:
        ev = torch.load(paths["runs_dir"] / rid / "eval_outputs.pt", map_location="cpu", weights_only=False)
        cols.append((summaries[rid]["group"], ev["preds"].to(torch.float32)))

    grid_path = paths["outputs_dir"] / f"stage46_grid_s{seed}.png"
    save_comparison_grid(cols, grid_indices, row_labels, grid_path, title=f"Stage 4-6 Val Grid (seed={seed})")
    print(f"\n[stage46 compare] Grid saved: {grid_path}")

    save_json(
        paths["outputs_dir"] / f"stage46_report_s{seed}.json",
        {
            "summaries": summaries,
            "bootstrap": boot_report,
            "standalone_latent_checks": standalone_checks,
            "grid_path": str(grid_path),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 4-6 experiment groups.")
    parser.add_argument(
        "group",
        choices=[
            "r8",
            "ae16",
            "v16",
            "h16",
            "q16",
            "q16_mix",
            "q16_local",
            "v16_mix",
            "v64_narrow",
            "v64_wide",
            "compare",
        ],
    )
    parser.add_argument("--work-dir", type=str, default="artifacts")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--layer-index", type=int, default=-1)
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "holdout"])
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    if args.group == "compare":
        run_compare(args.work_dir, seed=args.seed, eval_split=args.eval_split)
        return

    if args.group == "r8":
        res_bi = run_r8_bilinear(args.work_dir, eval_split=args.eval_split)
        print(json.dumps(res_bi, indent=2, ensure_ascii=False))
        res_cnn = run_stage46_group(
            "r8_cnn",
            work_dir=args.work_dir,
            seed=args.seed,
            steps=args.steps,
            batch_size=args.batch_size,
            precision=args.precision,
            eval_split=args.eval_split,
            device=device,
        )
        print(json.dumps(res_cnn, indent=2, ensure_ascii=False))
        return

    res = run_stage46_group(
        args.group,
        work_dir=args.work_dir,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        layer_index=args.layer_index,
        precision=args.precision,
        eval_split=args.eval_split,
        device=device,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
