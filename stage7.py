#!/usr/bin/env python3
"""Stage 7: Section 3 sanity checks + streaming 8x8 local color & intra-cell layout linear probes.

Implements SmolVLM_STL10_阶段7至9_单卡图像重建实验手册.md Sections 3 & 4:
  - Section 3.2 checks: synthetic 4-quadrant orientation, Cpre inverse pixel-shuffle vs Vout,
    connector.modality_projection(Cpre) vs Cpost.
  - Stage 7A targets:
      * 8x8 Local Color: non-overlapping 12x12 block RGB means -> (N, 64, 3)
      * Intra-Cell Layout: 4x 6x6 sub-blocks (TL, TR, BL, BR) minus parent 12x12 mean -> (N, 64, 12)
        Metric: Relative Error Reduction = 1 - SSE_model / SSE_zero
  - Stage 7B positions:
      RGB-ID, E0, E3, E6, E12, Vout-Avg, Cpre (12,288), Cpre-PCA (576, seed 1717),
      Cpost (576), Himg (576), Cpost-Shuffled (spatial mismatch control).
  - Saves Cpre-PCA (8x8x576) and best ViT layer (8x8x768) caches for Stage 8D.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vlm_recon.config import IMAGE_SIZE, VISION_INPUT_SIZE, get_project_paths
from vlm_recon.data import images_uint8_to_float, load_stl10_splits
from vlm_recon.utils import get_device, resolve_dtype, save_json
from vlm_recon.vlm import (
    _prepare_single_view_512_pil,
    extract_and_cache_llm_image_positions,
    load_smolvlm_and_processor,
    load_vision_features,
    resolve_model_source,
)


def compute_local_color_and_layout_targets(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """From (N, 3, 96, 96) float32 [0,1] images, compute:
      - color_8x8: (N, 64, 3) mean RGB of each 12x12 block (row-major 8x8)
      - layout_8x8: (N, 64, 12) signed residuals of 4x 6x6 sub-blocks (TL, TR, BL, BR) minus parent 12x12 mean
    """
    n = images.shape[0]
    # 16x16 grid of 6x6 non-overlapping sub-blocks: (N, 3, 16, 16)
    sub16 = F.avg_pool2d(images, kernel_size=6, stride=6)
    # Group into (N, 3, 8, 2, 8, 2) -> (N, 8, 8, 2, 2, 3)
    grouped = sub16.view(n, 3, 8, 2, 8, 2).permute(0, 2, 4, 3, 5, 1).contiguous()
    # Parent 12x12 mean = mean over 2x2 sub-blocks -> (N, 8, 8, 3)
    color_grid = grouped.mean(dim=(3, 4))
    # Signed residuals: (N, 8, 8, 2, 2, 3) -> TL, TR, BL, BR flattened to 12
    resid = (grouped - color_grid.unsqueeze(3).unsqueeze(4)).reshape(n, 64, 12)
    color = color_grid.reshape(n, 64, 3)
    return color, resid


def eval_color_predictions(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    """Evaluate unclipped linear predictions against [0,1] 8x8 RGB targets."""
    preds_f = preds.to(torch.float64)
    targets_f = targets.to(torch.float64)
    mse_per_img = (preds_f - targets_f).pow(2).mean(dim=(1, 2)).clamp_min(1e-12)
    psnr = float((10.0 * torch.log10(1.0 / mse_per_img)).mean().item())
    mae = float((preds_f - targets_f).abs().mean().item())
    oob = float(((preds_f < 0.0) | (preds_f > 1.0)).to(torch.float64).mean().item())
    return {"psnr": round(psnr, 4), "mae": round(mae, 5), "oob_rate": round(oob, 5)}


def eval_layout_predictions(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    """Relative error reduction = 1 - SSE_model / SSE_zero (accumulated over all elements)."""
    preds_f = preds.to(torch.float64)
    targets_f = targets.to(torch.float64)
    sse_model = float((preds_f - targets_f).pow(2).sum().item())
    sse_zero = float(targets_f.pow(2).sum().item())
    rer = 1.0 - (sse_model / max(sse_zero, 1e-12))
    mae = float((preds_f - targets_f).abs().mean().item())
    return {"rel_err_reduction": round(rer, 5), "mae": round(mae, 5)}


def fit_ridge_exact_gpu(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    lam: float = 1e-3,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standardize x on train only, then solve exact Ridge: min (1/M)||XW + b - Y||^2 + lam||W||^2."""
    if device is None:
        device = get_device()
    n_tr, p, d = x_train.shape
    n_va = x_val.shape[0]
    m_tr = n_tr * p
    k = y_train.shape[-1]

    # Compute channel mean & std over all M_tr positions in float64 for accuracy
    x_tr_2d = x_train.reshape(m_tr, d)
    mean = x_tr_2d.to(torch.float64).mean(dim=0)
    var = (x_tr_2d.to(torch.float64) - mean).pow(2).mean(dim=0)
    std = var.sqrt().clamp_min(1e-6)

    mean_f = mean.to(device=device, dtype=torch.float32)
    std_f = std.to(device=device, dtype=torch.float32)

    y_tr_2d = y_train.reshape(m_tr, k).to(torch.float64)
    y_mean = y_tr_2d.mean(dim=0).to(device=device, dtype=torch.float64)

    # Accumulate X^T X and X^T (Y - y_mean) in chunks to stay memory-safe
    xtx = torch.zeros((d, d), dtype=torch.float64, device=device)
    xty = torch.zeros((d, k), dtype=torch.float64, device=device)
    chunk = 8192
    for start in range(0, m_tr, chunk):
        end = min(start + chunk, m_tr)
        xb = ((x_tr_2d[start:end].to(device=device, dtype=torch.float32) - mean_f) / std_f).to(torch.float64)
        yb = y_tr_2d[start:end].to(device=device, dtype=torch.float64) - y_mean
        xtx.addmm_(xb.t(), xb)
        xty.addmm_(xb.t(), yb)

    xtx.div_(float(m_tr))
    xty.div_(float(m_tr))
    xtx.diagonal().add_(lam)

    w = torch.linalg.solve(xtx, xty)  # (D, K) fp64
    b = y_mean  # (K,) fp64

    # Predict train & val
    def _pred(x_3d: torch.Tensor) -> torch.Tensor:
        n_s = x_3d.shape[0]
        x_flat = x_3d.reshape(n_s * p, d)
        outs = []
        for s in range(0, x_flat.shape[0], chunk):
            e = min(s + chunk, x_flat.shape[0])
            xb = ((x_flat[s:e].to(device=device, dtype=torch.float32) - mean_f) / std_f).to(torch.float64)
            outs.append((xb @ w + b).to(torch.float32).cpu())
        return torch.cat(outs, dim=0).view(n_s, p, k)

    return _pred(x_train), _pred(x_val), w.cpu(), b.cpu()


def _get_vision_and_connector(vlm_model):
    inner = vlm_model.model if hasattr(vlm_model, "model") else vlm_model
    return inner.vision_model, inner.connector


def _pixel_shuffle_cpre(vout: torch.Tensor, connector) -> torch.Tensor:
    """Run native connector.pixel_shuffle(vout) -> (B, 64, 12288)."""
    if hasattr(connector, "pixel_shuffle"):
        return connector.pixel_shuffle(vout)
    # Fallback manual scale_factor=4 shuffle
    bsz, seq, dim = vout.shape
    side = int(seq ** 0.5)
    sf = getattr(connector, "scale_factor", 4)
    x = vout.view(bsz, side, side, dim)
    x = x.view(bsz, side, side // sf, dim * sf)
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.view(bsz, side // sf, side // sf, dim * sf * sf)
    x = x.permute(0, 2, 1, 3).contiguous()
    return x.view(bsz, (side // sf) * (side // sf), dim * sf * sf)


def _inverse_pixel_shuffle(cpre: torch.Tensor, sf: int = 4) -> torch.Tensor:
    """Exact inverse of Idefics3/SmolVLM pixel_shuffle: (B, 64, 12288) -> (B, 1024, 768)."""
    bsz, n_out, c_out = cpre.shape
    g = int(n_out ** 0.5)  # 8
    dim = c_out // (sf * sf)  # 768
    side = g * sf  # 32
    x = cpre.view(bsz, g, g, c_out).permute(0, 2, 1, 3).contiguous()
    x = x.view(bsz, g, side, dim * sf).permute(0, 2, 1, 3).contiguous()
    x = x.view(bsz, side, side, dim)
    return x.reshape(bsz, side * side, dim)


def _avg_32x32_to_8x8(h: torch.Tensor) -> torch.Tensor:
    """Average non-overlapping 4x4 patches of (B, 1024, 768) -> (B, 64, 768)."""
    bsz, seq, dim = h.shape
    x = h.view(bsz, 32, 32, dim).view(bsz, 8, 4, 8, 4, dim).mean(dim=(2, 4))
    return x.reshape(bsz, 64, dim)


@torch.no_grad()
def run_section3_checks(
    model,
    processor,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Section 3.2 checks: quadrant orientation, Cpre inverse shuffle, modality_projection vs Cpost."""
    vision_model, connector = _get_vision_and_connector(model)

    # 1. Synthetic 4-quadrant test image (TL=Red, TR=Green, BL=Blue, BR=White)
    syn = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    half = IMAGE_SIZE // 2
    syn[:half, :half] = [255, 0, 0]      # TL Red
    syn[:half, half:] = [0, 255, 0]      # TR Green
    syn[half:, :half] = [0, 0, 255]      # BL Blue
    syn[half:, half:] = [255, 255, 255]  # BR White
    syn_t = torch.from_numpy(syn).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    c8, _ = compute_local_color_and_layout_targets(syn_t)
    c8_grid = c8.view(8, 8, 3)
    quadrant_check = {
        "TL_red": [round(float(v), 3) for v in c8_grid[0, 0]],
        "TR_green": [round(float(v), 3) for v in c8_grid[0, 7]],
        "BL_blue": [round(float(v), 3) for v in c8_grid[7, 0]],
        "BR_white": [round(float(v), 3) for v in c8_grid[7, 7]],
        "orientation_ok": bool(
            c8_grid[0, 0, 0] > 0.99 and c8_grid[0, 7, 1] > 0.99
            and c8_grid[7, 0, 2] > 0.99 and c8_grid[7, 7].mean() > 0.99
        ),
    }

    # 2. Cpre inverse pixel-shuffle & modality_projection(Cpre) vs Cpost
    pil_syn = Image.fromarray(syn, mode="RGB").resize(
        (VISION_INPUT_SIZE, VISION_INPUT_SIZE), Image.Resampling.BICUBIC
    )
    proc_out = processor.image_processor(images=[pil_syn], do_image_splitting=False, return_tensors="pt")
    pv = proc_out["pixel_values"].to(device=device, dtype=dtype)
    pam = proc_out.get("pixel_attention_mask")
    if pam is not None:
        pam = pam.to(device=device)

    # Flatten (B, num_images, C, H, W) -> (B*num_images, C, H, W) for vision_model
    pv_flat = pv.view(-1, *pv.shape[-3:])
    if pam is not None:
        pam_flat = pam.view(-1, *pam.shape[-2:])
        v_out = vision_model(pixel_values=pv_flat, patch_attention_mask=pam_flat, output_hidden_states=True)
    else:
        v_out = vision_model(pixel_values=pv_flat, output_hidden_states=True)

    vout_tensor = v_out.last_hidden_state  # (1, 1024, 768)
    cpre = _pixel_shuffle_cpre(vout_tensor, connector)  # (1, 64, 12288)
    vout_rec = _inverse_pixel_shuffle(cpre, sf=getattr(connector, "scale_factor", 4))
    inv_err = float((vout_rec - vout_tensor).abs().max().item())

    cpost_from_cpre = connector.modality_projection(cpre)
    cpost_direct = connector(vout_tensor)
    proj_max_err = float((cpost_from_cpre - cpost_direct).abs().max().item())
    proj_rel_err = float(proj_max_err / max(float(cpost_direct.abs().max().item()), 1e-8))

    import transformers
    return {
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "model_class": type(model).__name__,
        "vision_model_class": type(vision_model).__name__,
        "num_vision_hidden_states": len(v_out.hidden_states),
        "vout_shape": list(vout_tensor.shape),
        "cpre_shape": list(cpre.shape),
        "cpost_shape": list(cpost_direct.shape),
        "quadrant_check": quadrant_check,
        "cpre_inverse_shuffle_max_abs_err": inv_err,
        "modality_proj_vs_connector_max_abs_err": proj_max_err,
        "modality_proj_vs_connector_rel_err": proj_rel_err,
    }


@torch.no_grad()
def extract_vit_and_cpre_streaming(
    splits: dict[str, Any],
    model,
    processor,
    device: torch.device,
    dtype: torch.dtype,
    y_color_tr: torch.Tensor,
    y_layout_tr: torch.Tensor,
    y_color_va: torch.Tensor,
    y_layout_va: torch.Tensor,
    cache_dir: Path,
    batch_size: int = 32,
    lam: float = 1e-3,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Single streaming pass over train (4000) & val (500):
      - Collects 8x8x768 for E0, E3, E6, E12, Vout-Avg (~410 MB each -> compact!)
      - Samples 8 unique positions per train image (seed 1717 -> 32,000x12,288) for Cpre-PCA
      - Accumulates exact Ridge normal equations (X^T X, X^T Y) for Cpre (12,288) on the fly!
    """
    vision_model, connector = _get_vision_and_connector(model)
    image_processor = processor.image_processor

    # Seed 1717: 8 unique positions per train image (4000 x 8 = 32,000 vectors)
    rng = np.random.default_rng(1717)
    n_train = splits["train_images"].shape[0]
    pca_pos_idx = np.stack([rng.choice(64, size=8, replace=False) for _ in range(n_train)], axis=0)

    vit_feats: dict[str, dict[str, list[torch.Tensor]]] = {
        k: {"train": [], "val": []} for k in ("E0", "E3", "E6", "E12", "Vout-Avg")
    }
    pca_samples_list: list[torch.Tensor] = []

    # Streaming stats for Cpre (12,288)
    d_cpre = 12288
    m_tr = n_train * 64
    cpre_sum = torch.zeros(d_cpre, dtype=torch.float64, device=device)
    cpre_sq_sum = torch.zeros(d_cpre, dtype=torch.float64, device=device)
    # Also accumulate raw X^T X and X^T Y in float64 to solve standardized Ridge in ONE pass!
    # Wait: using 1-pass raw moments: E[(X-mu)(X-mu)^T] = E[XX^T] - mu mu^T!
    cpre_xtx_raw = torch.zeros((d_cpre, d_cpre), dtype=torch.float64, device=device)
    cpre_xty_col_raw = torch.zeros((d_cpre, 3), dtype=torch.float64, device=device)
    cpre_xty_lay_raw = torch.zeros((d_cpre, 12), dtype=torch.float64, device=device)

    t0 = time.perf_counter()

    # Pass 1: Train (4,000 images)
    imgs_tr = splits["train_images"]
    for start in tqdm(range(0, n_train, batch_size), desc="Stage7 stream (train)"):
        end = min(start + batch_size, n_train)
        pil_batch = _prepare_single_view_512_pil(imgs_tr[start:end])
        proc_out = image_processor(images=pil_batch, do_image_splitting=False, return_tensors="pt")
        pv = proc_out["pixel_values"].to(device=device, dtype=dtype)
        pam = proc_out.get("pixel_attention_mask")
        pv_flat = pv.view(-1, *pv.shape[-3:])
        if pam is not None:
            pam_flat = pam.to(device=device).view(-1, *pam.shape[-2:])
            v_out = vision_model(pixel_values=pv_flat, patch_attention_mask=pam_flat, output_hidden_states=True)
        else:
            v_out = vision_model(pixel_values=pv_flat, output_hidden_states=True)

        hs = v_out.hidden_states  # len 13: hs[0]=E0, hs[3]=E3, hs[6]=E6, hs[12]=E12
        vit_feats["E0"]["train"].append(_avg_32x32_to_8x8(hs[0]).to(torch.float16).cpu())
        vit_feats["E3"]["train"].append(_avg_32x32_to_8x8(hs[3]).to(torch.float16).cpu())
        vit_feats["E6"]["train"].append(_avg_32x32_to_8x8(hs[6]).to(torch.float16).cpu())
        vit_feats["E12"]["train"].append(_avg_32x32_to_8x8(hs[12]).to(torch.float16).cpu())
        vit_feats["Vout-Avg"]["train"].append(_avg_32x32_to_8x8(v_out.last_hidden_state).to(torch.float16).cpu())

        cpre = _pixel_shuffle_cpre(v_out.last_hidden_state, connector)  # (B, 64, 12288)
        # Collect 8 sampled positions per image for PCA
        b_len = end - start
        idx_t = torch.from_numpy(pca_pos_idx[start:end]).to(device=device)
        gathered = torch.gather(
            cpre,
            dim=1,
            index=idx_t.unsqueeze(-1).expand(-1, -1, d_cpre),
        )  # (B, 8, 12288)
        pca_samples_list.append(gathered.reshape(-1, d_cpre).to(torch.float16).cpu())

        # Accumulate Cpre raw moments on GPU
        x_flat = cpre.reshape(-1, d_cpre).to(torch.float64)
        yc = y_color_tr[start:end].reshape(-1, 3).to(device=device, dtype=torch.float64)
        yl = y_layout_tr[start:end].reshape(-1, 12).to(device=device, dtype=torch.float64)
        cpre_sum.add_(x_flat.sum(dim=0))
        cpre_sq_sum.add_(x_flat.pow(2).sum(dim=0))
        cpre_xtx_raw.addmm_(x_flat.t(), x_flat)
        cpre_xty_col_raw.addmm_(x_flat.t(), yc)
        cpre_xty_lay_raw.addmm_(x_flat.t(), yl)

    # Fit exact standardized Ridge for Cpre (12,288) from 1-pass raw moments!
    mu = cpre_sum / float(m_tr)
    var = (cpre_sq_sum / float(m_tr) - mu.pow(2)).clamp_min(1e-12)
    std = var.sqrt().clamp_min(1e-6)
    inv_std = 1.0 / std

    # Standardized covariance: (E[XX^T] - mu mu^T) / (std_i * std_j)
    cov = (cpre_xtx_raw / float(m_tr)) - torch.outer(mu, mu)
    cov.mul_(inv_std.unsqueeze(1)).mul_(inv_std.unsqueeze(0))
    cov.diagonal().add_(lam)

    yc_mean = y_color_tr.reshape(m_tr, 3).to(device=device, dtype=torch.float64).mean(dim=0)
    yl_mean = y_layout_tr.reshape(m_tr, 12).to(device=device, dtype=torch.float64).mean(dim=0)
    rhs_col = ((cpre_xty_col_raw / float(m_tr)) - torch.outer(mu, yc_mean)) * inv_std.unsqueeze(1)
    rhs_lay = ((cpre_xty_lay_raw / float(m_tr)) - torch.outer(mu, yl_mean)) * inv_std.unsqueeze(1)

    w_cpre_col = torch.linalg.solve(cov, rhs_col)  # (12288, 3)
    w_cpre_lay = torch.linalg.solve(cov, rhs_lay)  # (12288, 12)
    del cpre_xtx_raw, cov
    torch.cuda.empty_cache()

    # Fit 576-dim PCA on 32,000 sampled Cpre vectors (centered, NOT whitened)
    t_pca = time.perf_counter()
    pca_x = torch.cat(pca_samples_list, dim=0).to(device=device, dtype=torch.float32)  # (32000, 12288)
    pca_mean = pca_x.mean(dim=0, keepdim=True)
    pca_xc = pca_x - pca_mean
    # Randomized SVD (torch.pca_lowrank) for fast, accurate top-576 directions
    torch.manual_seed(1717)
    _, S, V = torch.pca_lowrank(pca_xc, q=576, center=False, niter=4)
    total_var = float(pca_xc.pow(2).sum().item())
    explained_var_ratio = float(S.pow(2).sum().item() / max(total_var, 1e-12))
    pca_basis = V[:, :576].contiguous()  # (12288, 576)
    pca_mean_1d = pca_mean.squeeze(0).contiguous()  # (12288,)
    pca_seconds = time.perf_counter() - t_pca
    del pca_x, pca_xc, pca_samples_list
    torch.cuda.empty_cache()

    # Pass 2: Evaluate Cpre Ridge on Val + Project Cpre-PCA for Train & Val + collect Val ViT features
    cpre_pca_tr_chunks: list[torch.Tensor] = []
    cpre_col_tr_preds: list[torch.Tensor] = []
    cpre_lay_tr_preds: list[torch.Tensor] = []
    for start in tqdm(range(0, n_train, batch_size), desc="Stage7 Cpre-PCA & train eval"):
        end = min(start + batch_size, n_train)
        pil_batch = _prepare_single_view_512_pil(imgs_tr[start:end])
        proc_out = image_processor(images=pil_batch, do_image_splitting=False, return_tensors="pt")
        pv = proc_out["pixel_values"].to(device=device, dtype=dtype)
        pam = proc_out.get("pixel_attention_mask")
        pv_flat = pv.view(-1, *pv.shape[-3:])
        if pam is not None:
            pam_flat = pam.to(device=device).view(-1, *pam.shape[-2:])
            v_out = vision_model(pixel_values=pv_flat, patch_attention_mask=pam_flat, output_hidden_states=False)
        else:
            v_out = vision_model(pixel_values=pv_flat, output_hidden_states=False)
        cpre = _pixel_shuffle_cpre(v_out.last_hidden_state, connector)
        # Cpre-PCA projection
        z_pca = (cpre.to(torch.float32) - pca_mean_1d) @ pca_basis  # (B, 64, 576)
        cpre_pca_tr_chunks.append(z_pca.to(torch.bfloat16).cpu())
        # Cpre Ridge train predictions
        xn = (cpre.to(torch.float64) - mu) * inv_std
        cpre_col_tr_preds.append((xn @ w_cpre_col + yc_mean).to(torch.float32).cpu())
        cpre_lay_tr_preds.append((xn @ w_cpre_lay + yl_mean).to(torch.float32).cpu())

    imgs_va = splits["val_images"]
    n_val = imgs_va.shape[0]
    cpre_pca_va_chunks: list[torch.Tensor] = []
    cpre_col_va_preds: list[torch.Tensor] = []
    cpre_lay_va_preds: list[torch.Tensor] = []
    for start in tqdm(range(0, n_val, batch_size), desc="Stage7 stream (val)"):
        end = min(start + batch_size, n_val)
        pil_batch = _prepare_single_view_512_pil(imgs_va[start:end])
        proc_out = image_processor(images=pil_batch, do_image_splitting=False, return_tensors="pt")
        pv = proc_out["pixel_values"].to(device=device, dtype=dtype)
        pam = proc_out.get("pixel_attention_mask")
        pv_flat = pv.view(-1, *pv.shape[-3:])
        if pam is not None:
            pam_flat = pam.to(device=device).view(-1, *pam.shape[-2:])
            v_out = vision_model(pixel_values=pv_flat, patch_attention_mask=pam_flat, output_hidden_states=True)
        else:
            v_out = vision_model(pixel_values=pv_flat, output_hidden_states=True)

        hs = v_out.hidden_states
        vit_feats["E0"]["val"].append(_avg_32x32_to_8x8(hs[0]).to(torch.float16).cpu())
        vit_feats["E3"]["val"].append(_avg_32x32_to_8x8(hs[3]).to(torch.float16).cpu())
        vit_feats["E6"]["val"].append(_avg_32x32_to_8x8(hs[6]).to(torch.float16).cpu())
        vit_feats["E12"]["val"].append(_avg_32x32_to_8x8(hs[12]).to(torch.float16).cpu())
        vit_feats["Vout-Avg"]["val"].append(_avg_32x32_to_8x8(v_out.last_hidden_state).to(torch.float16).cpu())

        cpre = _pixel_shuffle_cpre(v_out.last_hidden_state, connector)
        z_pca = (cpre.to(torch.float32) - pca_mean_1d) @ pca_basis
        cpre_pca_va_chunks.append(z_pca.to(torch.bfloat16).cpu())

        xn = (cpre.to(torch.float64) - mu) * inv_std
        cpre_col_va_preds.append((xn @ w_cpre_col + yc_mean).to(torch.float32).cpu())
        cpre_lay_va_preds.append((xn @ w_cpre_lay + yl_mean).to(torch.float32).cpu())

    vit_packed = {
        k: {"train": torch.cat(v["train"], dim=0), "val": torch.cat(v["val"], dim=0)}
        for k, v in vit_feats.items()
    }
    cpre_pca_packed = {
        "train": torch.cat(cpre_pca_tr_chunks, dim=0),
        "val": torch.cat(cpre_pca_va_chunks, dim=0),
    }

    # Persist Cpre-PCA cache (and PCA basis + explained variance) for Stage 8D
    torch.save(
        {
            "train": cpre_pca_packed["train"],
            "val": cpre_pca_packed["val"],
            "pca_mean": pca_mean_1d.cpu(),
            "pca_basis": pca_basis.cpu(),
            "pca_pos_idx": pca_pos_idx,
            "explained_var_ratio": explained_var_ratio,
        },
        cache_dir / "cpre_pca576.pt",
    )
    # Also persist ViT 8x8x768 caches (compact ~410MB total for E3, E6, Vout-Avg) in case Stage 8D triggers
    torch.save(vit_packed, cache_dir / "vit_8x8_768.pt")

    cpre_meta = {
        "stream_seconds": round(time.perf_counter() - t0, 2),
        "pca_seconds": round(pca_seconds, 2),
        "pca_explained_var_ratio": round(explained_var_ratio, 5),
        "cpre_col_tr_pred": torch.cat(cpre_col_tr_preds, dim=0),
        "cpre_col_va_pred": torch.cat(cpre_col_va_preds, dim=0),
        "cpre_lay_tr_pred": torch.cat(cpre_lay_tr_preds, dim=0),
        "cpre_lay_va_pred": torch.cat(cpre_lay_va_preds, dim=0),
        "cpre_pca": cpre_pca_packed,
    }
    return vit_packed, cpre_meta


def save_8x8_probe_grid(
    columns: list[tuple[str, torch.Tensor]],
    indices: list[int],
    row_labels: list[str],
    out_path: Path,
) -> None:
    """Save 8x8 color probe comparison grid (nearest-neighbor upscaled)."""
    n_rows = len(indices)
    n_cols = len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.7 * n_cols, 1.5 * n_rows), squeeze=False)
    for c_idx, (name, tensor_64x3) in enumerate(columns):
        for r_idx, s_idx in enumerate(indices):
            ax = axes[r_idx, c_idx]
            img = tensor_64x3[s_idx].view(8, 8, 3).clamp(0.0, 1.0).numpy()
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r_idx == 0:
                ax.set_title(name, fontsize=9, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(row_labels[r_idx], fontsize=8, rotation=0, labelpad=32, va="center")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section 3 checks and Stage 7 probes.")
    parser.add_argument("--work-dir", type=str, default="artifacts")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lam", type=float, default=1e-3)
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = get_device(args.device)
    dtype = resolve_dtype(device, args.precision)
    paths = get_project_paths(args.work_dir)
    splits = load_stl10_splits(paths["cache_dir"])
    vision_cache = load_vision_features(paths["cache_dir"])
    model_source = resolve_model_source(paths["model_dir"])

    train_images = images_uint8_to_float(splits["train_images"])
    val_images = images_uint8_to_float(splits["val_images"])
    y_col_tr, y_lay_tr = compute_local_color_and_layout_targets(train_images)
    y_col_va, y_lay_va = compute_local_color_and_layout_targets(val_images)

    model, processor = load_smolvlm_and_processor(model_source, device=device, precision=args.precision)
    sec3 = run_section3_checks(model, processor, device=device, dtype=dtype)
    print("=== Section 3.2 Sanity Checks ===")
    print(json.dumps(sec3, indent=2))

    # Extract ViT layers + Cpre Ridge + Cpre-PCA in streaming pass
    vit_packed, cpre_meta = extract_vit_and_cpre_streaming(
        splits=splits,
        model=model,
        processor=processor,
        device=device,
        dtype=dtype,
        y_color_tr=y_col_tr,
        y_layout_tr=y_lay_tr,
        y_color_va=y_col_va,
        y_layout_va=y_lay_va,
        cache_dir=paths["cache_dir"],
        batch_size=args.batch_size,
        lam=args.lam,
    )
    del model
    torch.cuda.empty_cache()

    # Load Cpost & Himg caches
    cpost_tr = vision_cache["train_vision_features"]
    cpost_va = vision_cache["val_vision_features"]
    himg_out, himg_meta = extract_and_cache_llm_image_positions(
        vision_cache=vision_cache,
        model_source=model_source,
        cache_dir=paths["cache_dir"],
        device=device,
        precision=args.precision,
        batch_size=args.batch_size,
    )
    himg_tr = himg_out["train"]
    himg_va = himg_out["val"]

    # Build Cpost spatial-shuffled control (fixed seed 777)
    rng_shuf = np.random.default_rng(777)
    def _shuffle_positions(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        for i in range(x.shape[0]):
            perm = torch.from_numpy(rng_shuf.permutation(64))
            out[i] = x[i, perm]
        return out

    cpost_shuf_tr = _shuffle_positions(cpost_tr)
    cpost_shuf_va = _shuffle_positions(cpost_va)

    probe_sources: list[tuple[str, int, torch.Tensor, torch.Tensor, bool]] = [
        ("RGB-ID", 3, y_col_tr, y_col_va, False),
        ("E0", 768, vit_packed["E0"]["train"], vit_packed["E0"]["val"], True),
        ("E3", 768, vit_packed["E3"]["train"], vit_packed["E3"]["val"], True),
        ("E6", 768, vit_packed["E6"]["train"], vit_packed["E6"]["val"], True),
        ("E12", 768, vit_packed["E12"]["train"], vit_packed["E12"]["val"], True),
        ("Vout-Avg", 768, vit_packed["Vout-Avg"]["train"], vit_packed["Vout-Avg"]["val"], True),
        ("Cpre-PCA", 576, cpre_meta["cpre_pca"]["train"], cpre_meta["cpre_pca"]["val"], True),
        ("Cpost", 576, cpost_tr, cpost_va, True),
        ("Himg", 576, himg_tr, himg_va, True),
        ("Cpost-Shuffled", 576, cpost_shuf_tr, cpost_shuf_va, True),
    ]

    rows: list[dict[str, Any]] = []
    viz_cols: list[tuple[str, torch.Tensor]] = [("Target 8x8", y_col_va)]

    for name, dim, x_tr, x_va, do_layout in probe_sources:
        p_col_tr, p_col_va, _, _ = fit_ridge_exact_gpu(x_tr, y_col_tr, x_va, y_col_va, lam=args.lam, device=device)
        tr_col = eval_color_predictions(p_col_tr, y_col_tr)
        va_col = eval_color_predictions(p_col_va, y_col_va)

        if do_layout:
            _, p_lay_va, _, _ = fit_ridge_exact_gpu(x_tr, y_lay_tr, x_va, y_lay_va, lam=args.lam, device=device)
            va_lay = eval_layout_predictions(p_lay_va, y_lay_va)
            rer = va_lay["rel_err_reduction"]
        else:
            rer = None

        rows.append(
            {
                "position": name,
                "width": dim,
                "train_psnr": tr_col["psnr"],
                "val_psnr": va_col["psnr"],
                "val_mae": va_col["mae"],
                "oob_rate": va_col["oob_rate"],
                "layout_rer": rer,
            }
        )
        if name in ("E0", "E3", "E6", "E12", "Vout-Avg", "Cpre-PCA", "Cpost", "Himg"):
            viz_cols.append((name, p_col_va))

    # Insert Cpre (12,288) right before Cpre-PCA
    cpre_tr_col = eval_color_predictions(cpre_meta["cpre_col_tr_pred"], y_col_tr)
    cpre_va_col = eval_color_predictions(cpre_meta["cpre_col_va_pred"], y_col_va)
    cpre_va_lay = eval_layout_predictions(cpre_meta["cpre_lay_va_pred"], y_lay_va)
    cpre_row = {
        "position": "Cpre",
        "width": 12288,
        "train_psnr": cpre_tr_col["psnr"],
        "val_psnr": cpre_va_col["psnr"],
        "val_mae": cpre_va_col["mae"],
        "oob_rate": cpre_va_col["oob_rate"],
        "layout_rer": cpre_va_lay["rel_err_reduction"],
    }
    rows.insert(6, cpre_row)
    viz_cols.insert(6, ("Cpre", cpre_meta["cpre_col_va_pred"]))

    print("\n=== Stage 7B: Local 8x8 Color & Intra-Cell Layout Probe Table (lambda=0.001) ===")
    print("| Position | Width | Train 8×8 PSNR | Val 8×8 PSNR | RGB MAE | OOB Rate | Layout RER |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        rer_s = f"{100.0 * r['layout_rer']:.2f}%" if r["layout_rer"] is not None else "—"
        print(
            f"| {r['position']} | {r['width']:,} | {r['train_psnr']:.2f} | {r['val_psnr']:.2f} "
            f"| {r['val_mae']:.4f} | {100.0 * r['oob_rate']:.2f}% | {rer_s} |"
        )
    print(
        f"\nCpre-PCA explained variance ratio (top 576 / 12,288): "
        f"{100.0 * cpre_meta['pca_explained_var_ratio']:.2f}% "
        f"(PCA fit {cpre_meta['pca_seconds']}s, stream {cpre_meta['stream_seconds']}s)"
    )

    # Save 8x8 visualization grid (first 3 images per class = 30 rows)
    val_labels = splits["val_labels"].numpy()
    class_names = splits.get("class_names", [str(i) for i in range(10)])
    grid_idx, row_lbls = [], []
    for cls in range(10):
        for k, m_idx in enumerate(np.where(val_labels == cls)[0][:3]):
            grid_idx.append(int(m_idx))
            row_lbls.append(f"{cls}:{class_names[cls]} #{k+1}")
    grid_path = paths["outputs_dir"] / "stage7_8x8_probes.png"
    save_8x8_probe_grid(viz_cols, grid_idx, row_lbls, grid_path)

    report = {
        "section3_checks": sec3,
        "himg_meta": himg_meta,
        "lambda": args.lam,
        "pca_explained_var_ratio": cpre_meta["pca_explained_var_ratio"],
        "stream_seconds": cpre_meta["stream_seconds"],
        "pca_seconds": cpre_meta["pca_seconds"],
        "rows": rows,
        "grid_path": str(grid_path),
    }
    save_json(paths["outputs_dir"] / "stage7_report.json", report)
    print(f"[stage7] Report saved to {paths['outputs_dir'] / 'stage7_report.json'}")


if __name__ == "__main__":
    main()
