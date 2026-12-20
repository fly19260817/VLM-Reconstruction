#!/usr/bin/env python3
"""Qwen3-VL-4B-Instruct x CIFAR-10 Single-GPU Experiment Runner (P0 / P1 / P2).

Implements Qwen3-VL-4B_CIFAR10_单卡图像重建实验手册.md:
  - p0: 64-image dataflow checks, repeat/batch/cache consistency, 2,000-step overfit,
        standalone latent & swap check, 30-step Query grad check, throughput benchmark.
  - p1: 2,000 train / 500 val (M, R8-Bilinear, A, B, C0, C, D, E) + bootstrap CIs + grid.
  - p2: 10,000 train / 2,000 val formal subset (same pipeline, 100 ep Stage 1, 5 ep Stage 2).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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

from vlm_recon.qwen_cifar.data import load_cifar10_splits
from vlm_recon.qwen_cifar.metrics import (
    evaluate_qwen_cifar,
    paired_stratified_bootstrap_2000,
)
from vlm_recon.qwen_cifar.models import GroupAAutoencoder, QwenReadoutModel
from vlm_recon.qwen_cifar.vlm import (
    QWEN3_VL_MODEL_ID,
    Qwen3VLQueryWrapper,
    extract_and_cache_multilayer_features,
    extract_and_cache_split_features,
    init_query_table,
    load_qwen3_vl,
)
from vlm_recon.utils import (
    count_trainable_params,
    get_device,
    get_peak_memory_gib,
    reset_peak_memory,
    save_json,
    seed_everything,
)
from vlm_recon.viz import save_comparison_grid


def _l1_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Section 1: element-wise mean L1 + MSE on [0, 1] RGB (weights 1 each)."""
    p = pred.to(torch.float32)
    t = target.to(torch.float32)
    return F.l1_loss(p, t) + F.mse_loss(p, t)


def _build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.01,
    query_param: nn.Parameter | None = None,
    query_lr: float = 5e-4,
) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    if query_param is not None and query_param.requires_grad:
        groups.append({"params": [query_param], "lr": query_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def _warmup_cosine_factor(step: int, total_steps: int, warmup_steps: int, min_ratio: float, start_ratio: float = 0.1) -> float:
    """Linear warmup from start_ratio -> 1.0, then cosine decay from 1.0 -> min_ratio."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        frac = float(step) / float(max(1, warmup_steps))
        return start_ratio + (1.0 - start_ratio) * frac
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def _images_u8_to_f32(imgs: torch.Tensor) -> torch.Tensor:
    return imgs.to(torch.float32).div_(255.0)


@torch.no_grad()
def _eval_cached_model(
    model: nn.Module,
    feats: torch.Tensor,
    targets_f32: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    model.eval()
    preds_l, lat_l = [], []
    for s in range(0, feats.shape[0], batch_size):
        x = feats[s : s + batch_size].to(device=device, dtype=torch.float32)
        p, z = model(x)
        preds_l.append(p.cpu())
        lat_l.append(z.cpu())
    preds = torch.cat(preds_l, dim=0)
    lats = torch.cat(lat_l, dim=0)
    return evaluate_qwen_cifar(preds, targets_f32, labels), preds, lats


def _train_stage1_cached(
    group_name: str,
    model: nn.Module,
    tr_x: torch.Tensor,
    tr_y: torch.Tensor,
    tr_lbl: torch.Tensor,
    va_x: torch.Tensor,
    va_y: torch.Tensor,
    va_lbl: torch.Tensor,
    epochs: int,
    warmup_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Section 6.2 Stage 1 training for A, B, C0, E."""
    n_tr = tr_x.shape[0]
    steps_per_ep = math.ceil(n_tr / batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = warmup_epochs * steps_per_ep

    opt = _build_optimizer(model, lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda st: _warmup_cosine_factor(
            st, total_steps=total_steps, warmup_steps=warmup_steps, min_ratio=1e-5 / 3e-4, start_ratio=0.1
        ),
    )

    gen = torch.Generator().manual_seed(seed)
    reset_peak_memory(device)
    t0 = time.perf_counter()

    best_psnr = -1.0
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    curve = []
    updates = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = tr_x[idx].to(device=device, dtype=torch.float32)
            yb = tr_y[idx].to(device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            pred, _ = model(xb)
            loss = _l1_mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            updates += 1

        va_m, _, _ = _eval_cached_model(model, va_x, va_y, va_lbl, device=device, batch_size=batch_size)
        curve.append({"epoch": ep, "updates": updates, "val_psnr": va_m["psnr"], "val_ssim": va_m["ssim"]})
        if va_m["psnr"] > best_psnr:
            best_psnr = va_m["psnr"]
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed = time.perf_counter() - t0
    peak_mem = get_peak_memory_gib(device)

    model.load_state_dict(best_state)
    best_va_m, best_preds, best_lats = _eval_cached_model(model, va_x, va_y, va_lbl, device=device, batch_size=batch_size)
    tr_sub_n = min(500, n_tr)
    best_tr_m, _, _ = _eval_cached_model(model, tr_x[:tr_sub_n], tr_y[:tr_sub_n], tr_lbl[:tr_sub_n], device=device, batch_size=batch_size)

    return {
        "group": group_name,
        "best_epoch": best_ep,
        "total_epochs": len(curve),
        "updates_at_best": best_ep * steps_per_ep,
        "total_updates": updates,
        "trainable_params": count_trainable_params(model),
        "train_seconds": round(elapsed, 2),
        "peak_memory_gib": round(peak_mem, 4),
        "train_sub_psnr": best_tr_m["psnr"],
        "val_metrics": {k: v for k, v in best_va_m.items() if k != "per_image"},
        "per_image": best_va_m["per_image"],
        "curve": curve,
        "best_state": best_state,
        "preds": best_preds,
        "latents": best_lats,
    }


def run_p0(work_dir: str | Path, seed: int = 17, micro_bs: int = 4) -> None:
    """Section 6.1 P0: 64-image dataflow checks, overfit, standalone latent, Query grad, throughput."""
    device = get_device()
    base = Path(work_dir).resolve()
    out_dir = base / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_cifar10_splits(work_dir)
    p0_imgs_u8 = splits["p0_train"]["images"]  # (64, 3, 32, 32)
    p0_imgs_f32 = _images_u8_to_f32(p0_imgs_u8)
    p0_labels = splits["p0_train"]["labels"]

    t_load = time.perf_counter()
    model, processor = load_qwen3_vl(QWEN3_VL_MODEL_ID, device=device, gradient_checkpointing=True)
    load_sec = time.perf_counter() - t_load

    init_q = init_query_table(16, 2560, seed=seed)
    wrapper = Qwen3VLQueryWrapper(model, processor, init_q, trainable_queries=True).to(device)

    # 1. Repeatability, image sensitivity, single vs batch, online vs cached vision
    with torch.no_grad():
        q_a1 = wrapper.forward_online(p0_imgs_u8[:1])
        q_a2 = wrapper.forward_online(p0_imgs_u8[:1])
        q_b1 = wrapper.forward_online(p0_imgs_u8[1:2])
        q_batch = wrapper.forward_online(p0_imgs_u8[:4])

        img_emb, ds_list = wrapper.encode_vision_batch(p0_imgs_u8[:4])
        q_from_vis = wrapper.forward_from_vision(img_emb, ds_list)

    repeat_diff = float((q_a1 - q_a2).abs().max().item())
    diff_img_delta = float((q_a1 - q_b1).abs().mean().item())
    batch_vs_single = float((q_batch[:1] - q_a1).abs().max().item())
    online_vs_cached_vis = float((q_batch - q_from_vis).abs().max().item())

    # 2. Extract 64-image fixed Query cache
    p0_cache = extract_and_cache_split_features(
        wrapper, p0_imgs_u8, base / "cache" / f"p0_64_s{seed}.pt", batch_size=8, save_deepstack=True
    )

    # 3. 2,000-step overfit on 64 images (Batch 16, lr=0.001, wd=0.0)
    seed_everything(seed)
    readout = QwenReadoutModel().to(device)
    opt = torch.optim.AdamW(readout.parameters(), lr=1e-3, weight_decay=0.0)
    c0_f = p0_cache["c0_feats"].to(device=device, dtype=torch.float32)
    y_f = p0_imgs_f32.to(device=device, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)

    readout.train()
    for step in tqdm(range(1, 2001), desc="P0 64-img overfit"):
        idx = torch.randint(0, 64, (16,), generator=gen)
        opt.zero_grad(set_to_none=True)
        pred, _ = readout(c0_f[idx])
        loss = _l1_mse_loss(pred, y_f[idx])
        loss.backward()
        opt.step()

    readout.eval()
    with torch.no_grad():
        pred_cached, lat_cached = readout(c0_f)
        pred_online_4, _ = readout(q_batch.to(torch.float32))
    p0_metrics = evaluate_qwen_cifar(pred_cached, p0_imgs_f32, p0_labels)
    online_decode_diff = float((pred_cached[:4].cpu() - pred_online_4.cpu()).abs().max().item())

    # 4. Standalone latent decoding + latent swap check
    with torch.no_grad():
        repro_lat = readout.decode_from_latent(lat_cached.detach().clone())
        standalone_diff = float((repro_lat - pred_cached).abs().max().item())
        swapped_lat = lat_cached[:2].flip(0)
        swapped_out = readout.decode_from_latent(swapped_lat)
        swap_diff = float((swapped_out - pred_cached[:2].flip(0)).abs().max().item())

    # 5. 30-step Query learning check (D path) + frozen param checksum
    frozen_param = next(model.model.language_model.layers[0].parameters())
    frozen_checksum_before = float(frozen_param.detach().float().sum().item())
    q_before = wrapper.queries.detach().clone()

    opt_d = _build_optimizer(readout, lr=1e-4, weight_decay=0.01, query_param=wrapper.queries, query_lr=5e-4)
    vis64 = p0_cache["vis_64"]
    ds0, ds1, ds2 = p0_cache["ds_0"], p0_cache["ds_1"], p0_cache["ds_2"]

    step1_q_grad = None
    frozen_no_grad = None
    reset_peak_memory(device)
    t_bench = time.perf_counter()
    wrapper.train()
    readout.train()
    for step in range(1, 31):
        idx = torch.arange((step - 1) * micro_bs, step * micro_bs) % 64
        opt_d.zero_grad(set_to_none=True)
        q_out = wrapper.forward_from_vision(vis64[idx], [ds0[idx], ds1[idx], ds2[idx]])
        pred, _ = readout(q_out.to(torch.float32))
        loss = _l1_mse_loss(pred, y_f[idx])
        loss.backward()
        if step == 1:
            step1_q_grad = float(wrapper.queries.grad.norm().item()) if wrapper.queries.grad is not None else 0.0
            frozen_no_grad = all(p.grad is None for p in model.parameters())
        torch.nn.utils.clip_grad_norm_(list(readout.parameters()) + [wrapper.queries], 1.0)
        opt_d.step()

    torch.cuda.synchronize(device)
    bench_sec = time.perf_counter() - t_bench
    peak_mem_d = get_peak_memory_gib(device)
    q_delta = float((wrapper.queries.detach() - q_before).norm().item())
    frozen_checksum_after = float(frozen_param.detach().float().sum().item())

    import transformers
    report = {
        "model_id": QWEN3_VL_MODEL_ID,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "load_seconds": round(load_sec, 2),
        "prefix_len": wrapper.prefix_len,
        "total_len": wrapper.total_len,
        "rendered_template": wrapper.rendered_template,
        "readout_params": count_trainable_params(readout),
        "query_params": int(wrapper.queries.numel()),
        "total_d_trainable_params": count_trainable_params(readout) + int(wrapper.queries.numel()),
        "checks": {
            "repeat_max_abs_diff": repeat_diff,
            "diff_img_mean_abs_delta": diff_img_delta,
            "batch_vs_single_max_abs_diff": batch_vs_single,
            "online_vs_cached_vision_max_abs_diff": online_vs_cached_vis,
            "online_vs_cached_decode_max_abs_diff": online_decode_diff,
            "standalone_latent_max_abs_diff": standalone_diff,
            "latent_swap_max_abs_diff": swap_diff,
        },
        "overfit_64_2000steps": {
            "psnr": p0_metrics["psnr"],
            "ssim": p0_metrics["ssim"],
            "mae": p0_metrics["mae"],
            "ratio_r": p0_metrics["ratio_r"],
            "win_rate": p0_metrics["win_rate"],
        },
        "query_30step_check": {
            "micro_batch_size": micro_bs,
            "step1_query_grad_norm": round(step1_q_grad or 0.0, 6),
            "query_delta_norm_30steps": round(q_delta, 6),
            "frozen_llm_has_no_grad": frozen_no_grad,
            "frozen_param_checksum_unchanged": abs(frozen_checksum_before - frozen_checksum_after) == 0.0,
            "throughput_imgs_per_sec": round((30 * micro_bs) / bench_sec, 2),
            "peak_allocated_gib": round(peak_mem_d, 3),
        },
    }
    save_json(out_dir / f"p0_report_s{seed}.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def run_p1_or_p2(
    stage: str,
    work_dir: str | Path,
    seed: int = 17,
    micro_bs: int = 4,
    cache_bs: int = 16,
    skip_d: bool = False,
) -> None:
    """Run P1 (2k/500) or P2 (10k/2k): M, R8, A, B, C0, C, D, E + bootstrap CIs + grid."""
    assert stage in ("p1", "p2")
    device = get_device()
    base = Path(work_dir).resolve()
    out_dir = base / "outputs"
    run_dir = base / "runs" / f"{stage}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    splits = load_cifar10_splits(work_dir)
    tr_pack = splits[f"{stage}_train"]
    va_pack = splits[f"{stage}_val"]

    tr_u8, tr_lbl = tr_pack["images"], tr_pack["labels"]
    va_u8, va_lbl = va_pack["images"], va_pack["labels"]
    tr_f32 = _images_u8_to_f32(tr_u8)
    va_f32 = _images_u8_to_f32(va_u8)

    # Stage 1 & Stage 2 hyperparams from Sections 6.2 & 6.3
    s1_epochs = 40 if stage == "p1" else 100
    s1_warmup = 2 if stage == "p1" else 5
    s1_patience = 10 if stage == "p1" else 15
    s2_epochs = 3 if stage == "p1" else 5

    # 0. M (train mean image) & R8-Bilinear pixel reference
    mean_img = tr_f32.mean(dim=0, keepdim=True).expand_as(va_f32)
    m_metrics = evaluate_qwen_cifar(mean_img, va_f32, va_lbl)

    r8_up = F.interpolate(F.interpolate(va_f32, size=(8, 8), mode="area"), size=(32, 32), mode="bilinear", align_corners=False)
    r8_metrics = evaluate_qwen_cifar(r8_up, va_f32, va_lbl)

    # 1. Extract/load Qwen3-VL feature caches (B, C0, E, + vis_64/ds_0..2 for fast D)
    init_q = init_query_table(16, 2560, seed=seed)
    tr_cache_path = base / "cache" / f"{stage}_train_s{seed}.pt"
    va_cache_path = base / "cache" / f"{stage}_val_s{seed}.pt"

    if not (tr_cache_path.exists() and va_cache_path.exists()):
        vlm_model, processor = load_qwen3_vl(QWEN3_VL_MODEL_ID, device=device, gradient_checkpointing=False)
        wrapper = Qwen3VLQueryWrapper(vlm_model, processor, init_q, trainable_queries=False).to(device)
        tr_cache = extract_and_cache_split_features(wrapper, tr_u8, tr_cache_path, batch_size=cache_bs, save_deepstack=True)
        va_cache = extract_and_cache_split_features(wrapper, va_u8, va_cache_path, batch_size=cache_bs, save_deepstack=True)
        del wrapper, vlm_model
        torch.cuda.empty_cache()
    else:
        tr_cache = torch.load(tr_cache_path, map_location="cpu", weights_only=False)
        va_cache = torch.load(va_cache_path, map_location="cpu", weights_only=False)

    # 2. Stage 1: Train A, B, C0, E (identical decoder initial weights across B/C0/E)
    seed_everything(seed)
    model_a = GroupAAutoencoder().to(device)
    res_a = _train_stage1_cached(
        "A", model_a, tr_f32, tr_f32, tr_lbl, va_f32, va_f32, va_lbl,
        epochs=s1_epochs, warmup_epochs=s1_warmup, patience=s1_patience, seed=seed, device=device,
    )

    seed_everything(seed)
    base_readout_init = copy.deepcopy(QwenReadoutModel().state_dict())

    def _new_readout() -> QwenReadoutModel:
        m = QwenReadoutModel().to(device)
        m.load_state_dict(copy.deepcopy(base_readout_init))
        return m

    res_b = _train_stage1_cached(
        "B", _new_readout(), tr_cache["b_feats"], tr_f32, tr_lbl, va_cache["b_feats"], va_f32, va_lbl,
        epochs=s1_epochs, warmup_epochs=s1_warmup, patience=s1_patience, seed=seed, device=device,
    )
    res_c0 = _train_stage1_cached(
        "C0", _new_readout(), tr_cache["c0_feats"], tr_f32, tr_lbl, va_cache["c0_feats"], va_f32, va_lbl,
        epochs=s1_epochs, warmup_epochs=s1_warmup, patience=s1_patience, seed=seed, device=device,
    )
    res_e = _train_stage1_cached(
        "E", _new_readout(), tr_cache["e_feats"], tr_f32, tr_lbl, va_cache["e_feats"], va_f32, va_lbl,
        epochs=s1_epochs, warmup_epochs=s1_warmup, patience=s1_patience, seed=seed, device=device,
    )

    # 3. Stage 2: Fork C and D from exact C0 best checkpoint with identical epoch shuffle order
    eff_bs = 32
    n_tr = tr_u8.shape[0]
    updates_per_ep = math.ceil(n_tr / eff_bs)
    total_s2_updates = s2_epochs * updates_per_ep
    s2_warmup = max(1, int(round(0.05 * total_s2_updates)))

    gen_s2 = torch.Generator().manual_seed(seed + 1000)
    epoch_perms = [torch.randperm(n_tr, generator=gen_s2) for _ in range(s2_epochs)]

    # 3a. Group C (frozen Query continued training, cached C0 features)
    model_c = _new_readout()
    model_c.load_state_dict(copy.deepcopy(res_c0["best_state"]))
    opt_c = _build_optimizer(model_c, lr=1e-4, weight_decay=0.01)
    sched_c = torch.optim.lr_scheduler.LambdaLR(
        opt_c,
        lr_lambda=lambda st: _warmup_cosine_factor(st, total_s2_updates, s2_warmup, min_ratio=0.1, start_ratio=0.1),
    )

    reset_peak_memory(device)
    t_c = time.perf_counter()
    c_curve = [{"epoch": 0, "val_psnr": res_c0["val_metrics"]["psnr"], "val_ssim": res_c0["val_metrics"]["ssim"]}]
    c_best_psnr = res_c0["val_metrics"]["psnr"]
    c_best_ep = 0
    for ep_i, perm in enumerate(epoch_perms, start=1):
        model_c.train()
        for s in range(0, n_tr, eff_bs):
            idx = perm[s : s + eff_bs]
            xb = tr_cache["c0_feats"][idx].to(device=device, dtype=torch.float32)
            yb = tr_f32[idx].to(device=device, dtype=torch.float32)
            opt_c.zero_grad(set_to_none=True)
            pred, _ = model_c(xb)
            loss = _l1_mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_c.parameters(), 1.0)
            opt_c.step()
            sched_c.step()
        cm, _, _ = _eval_cached_model(model_c, va_cache["c0_feats"], va_f32, va_lbl, device=device)
        c_curve.append({"epoch": ep_i, "val_psnr": cm["psnr"], "val_ssim": cm["ssim"]})
        if cm["psnr"] > c_best_psnr:
            c_best_psnr = cm["psnr"]
            c_best_ep = ep_i
    c_sec = time.perf_counter() - t_c
    c_peak = get_peak_memory_gib(device)
    c_final_m, c_final_preds, c_final_lats = _eval_cached_model(model_c, va_cache["c0_feats"], va_f32, va_lbl, device=device)

    # 3b. Group D (trainable Query through frozen 36-layer Qwen3-VL with native DeepStack & mRoPE)
    res_d = None
    d_final_preds = None
    standalone_d = None
    if not skip_d:
        vlm_model, processor = load_qwen3_vl(QWEN3_VL_MODEL_ID, device=device, gradient_checkpointing=True)
        wrapper = Qwen3VLQueryWrapper(vlm_model, processor, init_q, trainable_queries=True).to(device)
        model_d = _new_readout()
        model_d.load_state_dict(copy.deepcopy(res_c0["best_state"]))
        opt_d = _build_optimizer(model_d, lr=1e-4, weight_decay=0.01, query_param=wrapper.queries, query_lr=5e-4)
        sched_d = torch.optim.lr_scheduler.LambdaLR(
            opt_d,
            lr_lambda=lambda st: _warmup_cosine_factor(st, total_s2_updates, s2_warmup, min_ratio=0.1, start_ratio=0.1),
        )

        tr_v64, tr_ds0, tr_ds1, tr_ds2 = tr_cache["vis_64"], tr_cache["ds_0"], tr_cache["ds_1"], tr_cache["ds_2"]
        va_v64, va_ds0, va_ds1, va_ds2 = va_cache["vis_64"], va_cache["ds_0"], va_cache["ds_1"], va_cache["ds_2"]

        @torch.no_grad()
        def _eval_d() -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
            wrapper.eval()
            model_d.eval()
            ps, ls = [], []
            for s in range(0, va_u8.shape[0], max(8, micro_bs * 2)):
                e = min(s + max(8, micro_bs * 2), va_u8.shape[0])
                q_h = wrapper.forward_from_vision(va_v64[s:e], [va_ds0[s:e], va_ds1[s:e], va_ds2[s:e]])
                p, z = model_d(q_h.to(torch.float32))
                ps.append(p.cpu())
                ls.append(z.cpu())
            preds_all = torch.cat(ps, dim=0)
            lats_all = torch.cat(ls, dim=0)
            return evaluate_qwen_cifar(preds_all, va_f32, va_lbl), preds_all, lats_all

        reset_peak_memory(device)
        t_d = time.perf_counter()
        d_curve = [{"epoch": 0, "val_psnr": res_c0["val_metrics"]["psnr"], "val_ssim": res_c0["val_metrics"]["ssim"]}]
        d_best_psnr = res_c0["val_metrics"]["psnr"]
        d_best_ep = 0
        q_init_snap = wrapper.queries.detach().clone().cpu()

        for ep_i, perm in enumerate(epoch_perms, start=1):
            wrapper.train()
            model_d.train()
            pbar = tqdm(range(0, n_tr, eff_bs), desc=f"{stage.upper()} Group D ep {ep_i}/{s2_epochs}")
            for s in pbar:
                batch_idx = perm[s : s + eff_bs]
                b_total = len(batch_idx)
                opt_d.zero_grad(set_to_none=True)
                batch_loss_val = 0.0
                for ms in range(0, b_total, micro_bs):
                    sub_idx = batch_idx[ms : ms + micro_bs]
                    weight = float(len(sub_idx)) / float(b_total)
                    q_h = wrapper.forward_from_vision(
                        tr_v64[sub_idx], [tr_ds0[sub_idx], tr_ds1[sub_idx], tr_ds2[sub_idx]]
                    )
                    pred, _ = model_d(q_h.to(torch.float32))
                    yb = tr_f32[sub_idx].to(device=device, dtype=torch.float32)
                    loss = _l1_mse_loss(pred, yb) * weight
                    loss.backward()
                    batch_loss_val += float(loss.item())
                torch.nn.utils.clip_grad_norm_(list(model_d.parameters()) + [wrapper.queries], 1.0)
                opt_d.step()
                sched_d.step()
                pbar.set_postfix(loss=f"{batch_loss_val:.4f}")

            dm, _, _ = _eval_d()
            d_curve.append({"epoch": ep_i, "val_psnr": dm["psnr"], "val_ssim": dm["ssim"]})
            if dm["psnr"] > d_best_psnr:
                d_best_psnr = dm["psnr"]
                d_best_ep = ep_i

        d_sec = time.perf_counter() - t_d
        d_peak = get_peak_memory_gib(device)
        d_final_m, d_final_preds, d_final_lats = _eval_d()
        q_delta = float((wrapper.queries.detach().cpu() - q_init_snap).norm().item())

        # Unload VLM completely and run standalone latent decoding check
        del wrapper, vlm_model
        torch.cuda.empty_cache()
        model_d.eval()
        with torch.no_grad():
            repro_d = torch.cat(
                [model_d.decode_from_latent(d_final_lats[s : s + 128].to(device)).cpu() for s in range(0, d_final_lats.shape[0], 128)],
                dim=0,
            )
        repro_d_m = evaluate_qwen_cifar(repro_d, va_f32, va_lbl)
        standalone_d = {
            "latent_shape": list(d_final_lats.shape),
            "online_psnr": d_final_m["psnr"],
            "standalone_psnr": repro_d_m["psnr"],
            "max_abs_diff": round(float((repro_d - d_final_preds).abs().max().item()), 6),
            "verified": abs(repro_d_m["psnr"] - d_final_m["psnr"]) < 1e-3,
        }

        res_d = {
            "group": "D",
            "s2_epochs": s2_epochs,
            "s2_updates": total_s2_updates,
            "best_epoch": d_best_ep,
            "best_val_psnr": d_best_psnr,
            "query_delta_norm": round(q_delta, 6),
            "trainable_params": count_trainable_params(model_d) + 16 * 2560,
            "train_seconds": round(d_sec, 2),
            "peak_memory_gib": round(d_peak, 4),
            "val_metrics": {k: v for k, v in d_final_m.items() if k != "per_image"},
            "per_image": d_final_m["per_image"],
            "curve": d_curve,
        }

    # Summary table (Section 11.2)
    print(f"\n=== {stage.upper()} Reconstruction Summary (Seed={seed}, Val={va_u8.shape[0]}) ===")
    print("| Method | Updates | PSNR ↑ | SSIM ↑ | MAE ↓ | MSE ↓ | Mismatch MSE | R ↑ | Win Rate ↑ | Time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _row(name: str, upd: str, m: dict[str, Any], sec: float) -> None:
        print(
            f"| {name} | {upd} | {m['psnr']:.2f} | {m['ssim']:.4f} | {m['mae']:.4f} "
            f"| {m['mse']:.5f} | {m['mismatch_mse']:.5f} | {m['ratio_r']:.3f} | {100.0*m['win_rate']:.1f}% | {sec:.1f} |"
        )

    _row("M (Train Mean)", "—", m_metrics, 0.0)
    _row("R8-Bilinear (Ref)", "—", r8_metrics, 0.0)
    _row("A (CNN AE)", str(res_a["updates_at_best"]), res_a["val_metrics"], res_a["train_seconds"])
    _row("B (Vision Pool)", str(res_b["updates_at_best"]), res_b["val_metrics"], res_b["train_seconds"])
    _row("C0 (Pre-Fork)", str(res_c0["updates_at_best"]), res_c0["val_metrics"], res_c0["train_seconds"])
    _row("C (Fixed Q Cont.)", f"{res_c0['updates_at_best']}+{total_s2_updates}", c_final_m, c_sec)
    if res_d is not None:
        _row("D (Learnable Q)", f"{res_c0['updates_at_best']}+{total_s2_updates}", res_d["val_metrics"], res_d["train_seconds"])
    _row("E (LLM Vis Pos)", str(res_e["updates_at_best"]), res_e["val_metrics"], res_e["train_seconds"])

    # Paired bootstrap CIs (Section 11.3)
    lbl_np = va_lbl.numpy()
    boot = {}
    pairs = [
        ("E - B", res_e["per_image"], res_b["per_image"]),
    ]
    if res_d is not None:
        pairs = [
            ("D - C", res_d["per_image"], c_final_m["per_image"]),
            ("D - B", res_d["per_image"], res_b["per_image"]),
            ("E - B", res_e["per_image"], res_b["per_image"]),
            ("D - A", res_d["per_image"], res_a["per_image"]),
        ]
    print("\nPaired class-stratified bootstrap 95% CI (2,000 resamples):")
    for label, pa, pb in pairs:
        ci_p = paired_stratified_bootstrap_2000(pa["psnr"], pb["psnr"], lbl_np)
        ci_s = paired_stratified_bootstrap_2000(pa["ssim"], pb["ssim"], lbl_np)
        boot[label] = {"psnr": ci_p, "ssim": ci_s}
        print(
            f"  {label}: ΔPSNR={ci_p['mean_diff']:+.3f} [{ci_p['ci_low']:+.3f}, {ci_p['ci_high']:+.3f}] | "
            f"ΔSSIM={ci_s['mean_diff']:+.4f} [{ci_s['ci_low']:+.4f}, {ci_s['ci_high']:+.4f}]"
        )

    if standalone_d is not None:
        print("\nStandalone latent decoding check (Group D, VLM unloaded):")
        print(json.dumps(standalone_d, indent=2))

    # Save 30-image grid (first 3 per class)
    grid_idx, row_lbls = [], []
    class_names = splits["class_names"]
    for cls in range(10):
        for k, m_idx in enumerate(np.where(lbl_np == cls)[0][:3]):
            grid_idx.append(int(m_idx))
            row_lbls.append(f"{cls}:{class_names[cls]} #{k+1}")
    cols = [
        ("Input", va_f32),
        ("A (AE)", res_a["preds"]),
        ("B (Vis)", res_b["preds"]),
        ("C (FixQ)", c_final_preds),
    ]
    if d_final_preds is not None:
        cols.append(("D (LearnQ)", d_final_preds))
    cols.append(("E (LLMVis)", res_e["preds"]))
    grid_path = out_dir / f"qwen_cifar_{stage}_s{seed}_grid.png"
    save_comparison_grid(cols, grid_idx, row_lbls, grid_path, title=f"Qwen3-VL-4B x CIFAR-10 {stage.upper()} (seed={seed})")

    report = {
        "stage": stage,
        "seed": seed,
        "cache_seconds": {"train": tr_cache["cache_seconds"], "val": va_cache["cache_seconds"]},
        "M": {k: v for k, v in m_metrics.items() if k != "per_image"},
        "R8_Bilinear": {k: v for k, v in r8_metrics.items() if k != "per_image"},
        "A": {k: v for k, v in res_a.items() if k not in ("best_state", "preds", "latents", "per_image")},
        "B": {k: v for k, v in res_b.items() if k not in ("best_state", "preds", "latents", "per_image")},
        "C0": {k: v for k, v in res_c0.items() if k not in ("best_state", "preds", "latents", "per_image")},
        "C": {
            "s2_epochs": s2_epochs, "s2_updates": total_s2_updates, "best_epoch": c_best_ep,
            "best_val_psnr": c_best_psnr, "train_seconds": round(c_sec, 2), "peak_memory_gib": round(c_peak, 4),
            "val_metrics": {k: v for k, v in c_final_m.items() if k != "per_image"}, "curve": c_curve,
        },
        "D": {k: v for k, v in res_d.items() if k != "per_image"} if res_d else None,
        "E": {k: v for k, v in res_e.items() if k not in ("best_state", "preds", "latents", "per_image")},
        "bootstrap": boot,
        "standalone_d": standalone_d,
        "grid_path": str(grid_path),
    }
    save_json(out_dir / f"qwen_cifar_{stage}_s{seed}_report.json", report)
    print(f"\n[{stage}] Report saved to {out_dir / f'qwen_cifar_{stage}_s{seed}_report.json'}")


def run_layers_probe(
    split_stage: str = "p1",
    work_dir: str | Path = "artifacts_qwen",
    seed: int = 17,
    cache_bs: int = 16,
) -> None:
    """Section 10.1: Intermediate layer probe (layers 9, 18, 27, 36_pre, 36_post) for fixed Query & image positions."""
    assert split_stage in ("p1", "p2")
    device = get_device()
    base = Path(work_dir).resolve()
    out_dir = base / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_cifar10_splits(work_dir)
    tr_pack, va_pack = splits[f"{split_stage}_train"], splits[f"{split_stage}_val"]
    tr_u8, tr_lbl = tr_pack["images"], tr_pack["labels"]
    va_u8, va_lbl = va_pack["images"], va_pack["labels"]
    tr_f32, va_f32 = _images_u8_to_f32(tr_u8), _images_u8_to_f32(va_u8)

    tr_cpath = base / "cache" / f"{split_stage}_layers_train_s{seed}.pt"
    va_cpath = base / "cache" / f"{split_stage}_layers_val_s{seed}.pt"
    if not (tr_cpath.exists() and va_cpath.exists()):
        init_q = init_query_table(16, 2560, seed=seed)
        vlm_model, processor = load_qwen3_vl(QWEN3_VL_MODEL_ID, device=device, gradient_checkpointing=False)
        wrapper = Qwen3VLQueryWrapper(vlm_model, processor, init_q, trainable_queries=False).to(device)
        tr_ml = extract_and_cache_multilayer_features(wrapper, tr_u8, tr_cpath, batch_size=cache_bs)
        va_ml = extract_and_cache_multilayer_features(wrapper, va_u8, va_cpath, batch_size=cache_bs)
        del wrapper, vlm_model
        torch.cuda.empty_cache()
    else:
        tr_ml = torch.load(tr_cpath, map_location="cpu", weights_only=False)
        va_ml = torch.load(va_cpath, map_location="cpu", weights_only=False)

    s1_epochs = 40 if split_stage == "p1" else 100
    s1_warmup = 2 if split_stage == "p1" else 5
    s1_patience = 10 if split_stage == "p1" else 15

    seed_everything(seed)
    base_init = copy.deepcopy(QwenReadoutModel().state_dict())

    results: dict[str, Any] = {}
    print(f"\n=== Section 10.1 Layer Probe ({split_stage.upper()}, Seed={seed}) ===")
    print("| Branch | Layer | Best Ep | PSNR ↑ | SSIM ↑ | MAE ↓ | R ↑ | Win Rate ↑ |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")

    for branch, feat_key in (("Fixed-Query (C0)", "q_feats"), ("LLM-VisPos (E)", "e_feats")):
        for lk in tr_ml["keys"]:
            m = QwenReadoutModel().to(device)
            m.load_state_dict(copy.deepcopy(base_init))
            r = _train_stage1_cached(
                f"{branch}_{lk}", m, tr_ml[feat_key][lk], tr_f32, tr_lbl, va_ml[feat_key][lk], va_f32, va_lbl,
                epochs=s1_epochs, warmup_epochs=s1_warmup, patience=s1_patience, seed=seed, device=device,
            )
            vm = r["val_metrics"]
            results[f"{feat_key}_{lk}"] = {k: v for k, v in r.items() if k not in ("best_state", "preds", "latents", "per_image")}
            print(
                f"| {branch} | {lk} | {r['best_epoch']} | {vm['psnr']:.2f} | {vm['ssim']:.4f} "
                f"| {vm['mae']:.4f} | {vm['ratio_r']:.3f} | {100.0*vm['win_rate']:.1f}% |"
            )

    out_path = out_dir / f"qwen_cifar_layers_{split_stage}_s{seed}.json"
    save_json(out_path, {"split_stage": split_stage, "seed": seed, "results": results})
    print(f"\n[layers] Saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-VL-4B x CIFAR-10 experiment runner.")
    parser.add_argument("stage", choices=["p0", "p1", "p2", "layers"])
    parser.add_argument("--work-dir", type=str, default="artifacts_qwen")
    parser.add_argument("--split-stage", type=str, default="p1", choices=["p1", "p2"], help="Used by `layers`.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--micro-bs", type=int, default=4)
    parser.add_argument("--cache-bs", type=int, default=16)
    parser.add_argument("--skip-d", action="store_true")
    args = parser.parse_args()

    if args.stage == "p0":
        run_p0(args.work_dir, seed=args.seed, micro_bs=args.micro_bs)
    elif args.stage == "layers":
        run_layers_probe(args.split_stage, work_dir=args.work_dir, seed=args.seed, cache_bs=args.cache_bs)
    else:
        run_p1_or_p2(
            args.stage,
            work_dir=args.work_dir,
            seed=args.seed,
            micro_bs=args.micro_bs,
            cache_bs=args.cache_bs,
            skip_d=args.skip_d,
        )


if __name__ == "__main__":
    main()
