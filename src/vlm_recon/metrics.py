"""Reconstruction metrics, same-class cyclic mismatch, and stratified paired bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import BOOTSTRAP_RESAMPLES


def per_image_mse(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return per-image MSE of shape (N,) for tensors in [0, 1]."""
    return (preds - targets).pow(2).mean(dim=(1, 2, 3))


def per_image_psnr(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Return per-image PSNR = 10 * log10(1 / MSE) of shape (N,)."""
    mse = per_image_mse(preds, targets).clamp_min(eps)
    return 10.0 * torch.log10(1.0 / mse)


def per_image_lowfreq_psnr(
    preds: torch.Tensor,
    targets: torch.Tensor,
    grid_size: int = 16,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Average-pool both images to grid_size x grid_size (16x16), then compute per-image PSNR."""
    p_low = F.adaptive_avg_pool2d(preds, (grid_size, grid_size))
    t_low = F.adaptive_avg_pool2d(targets, (grid_size, grid_size))
    return per_image_psnr(p_low, t_low, eps=eps)


def per_image_mae(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return (preds - targets).abs().mean(dim=(1, 2, 3))


def build_same_class_cyclic_permutation(labels: torch.Tensor) -> torch.Tensor:
    """For each class c, map sample k -> sample (k + 1) % n_c within that class."""
    labels_np = labels.cpu().numpy()
    perm = np.arange(len(labels_np), dtype=np.int64)
    for cls in np.unique(labels_np):
        idx = np.where(labels_np == cls)[0]
        if len(idx) > 1:
            perm[idx] = np.roll(idx, -1)
    return torch.from_numpy(perm)


def evaluate_reconstructions(
    preds: torch.Tensor,
    targets: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, Any]:
    """Compute full suite of per-image and aggregate metrics."""
    preds_f = preds.detach().to(dtype=torch.float32, device="cpu").clamp(0.0, 1.0)
    targets_f = targets.detach().to(dtype=torch.float32, device="cpu").clamp(0.0, 1.0)
    labels_cpu = labels.detach().cpu()

    psnr_vec = per_image_psnr(preds_f, targets_f)
    lowfreq_psnr_vec = per_image_lowfreq_psnr(preds_f, targets_f, grid_size=16)
    mae_vec = per_image_mae(preds_f, targets_f)

    perm = build_same_class_cyclic_permutation(labels_cpu)
    mismatch_preds = preds_f[perm]
    mismatch_psnr_vec = per_image_psnr(mismatch_preds, targets_f)

    wins = psnr_vec > mismatch_psnr_vec
    win_count = int(wins.sum().item())
    total = int(len(psnr_vec))

    return {
        "psnr_mean": float(psnr_vec.mean().item()),
        "lowfreq_psnr_16_mean": float(lowfreq_psnr_vec.mean().item()),
        "rgb_mae_mean": float(mae_vec.mean().item()),
        "mismatch_psnr_mean": float(mismatch_psnr_vec.mean().item()),
        "mismatch_margin_mean": float((psnr_vec - mismatch_psnr_vec).mean().item()),
        "win_count": win_count,
        "total_samples": total,
        "win_rate": float(win_count / max(1, total)),
        "per_image": {
            "psnr": psnr_vec.numpy().tolist(),
            "lowfreq_psnr_16": lowfreq_psnr_vec.numpy().tolist(),
            "rgb_mae": mae_vec.numpy().tolist(),
            "mismatch_psnr": mismatch_psnr_vec.numpy().tolist(),
        },
    }


def stratified_paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 1138,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Class-stratified paired bootstrap CI for mean(scores_a - scores_b)."""
    diffs = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)

    class_groups = [np.where(labels_arr == cls)[0] for cls in sorted(np.unique(labels_arr))]
    n_total = len(diffs)
    boot_means = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        acc = 0.0
        for idx in class_groups:
            chosen = rng.choice(idx, size=len(idx), replace=True)
            acc += diffs[chosen].sum()
        boot_means[b] = acc / n_total

    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": low,
        "ci_high": high,
        "n_resamples": int(n_resamples),
    }


def evaluate_train_mean_baseline(
    train_images: torch.Tensor,
    eval_images: torch.Tensor,
) -> dict[str, float]:
    """Pixel-wise mean RGB of train split evaluated on eval split."""
    mean_img = train_images.to(torch.float32).mean(dim=0, keepdim=True)
    preds = mean_img.expand_as(eval_images)
    return {
        "psnr_mean": float(per_image_psnr(preds, eval_images).mean().item()),
        "lowfreq_psnr_16_mean": float(per_image_lowfreq_psnr(preds, eval_images).mean().item()),
        "rgb_mae_mean": float(per_image_mae(preds, eval_images).mean().item()),
    }


def evaluate_rgb_downsample_references(
    eval_images: torch.Tensor,
    sizes: tuple[int, ...] = (4, 8, 16),
) -> dict[str, dict[str, float]]:
    """Area-average downsample RGB to s x s, bilinear upsample to 96x96, evaluate PSNR."""
    target_h, target_w = eval_images.shape[-2], eval_images.shape[-1]
    out: dict[str, dict[str, float]] = {}
    for s in sizes:
        down = F.interpolate(eval_images, size=(s, s), mode="area")
        up = F.interpolate(down, size=(target_h, target_w), mode="bilinear", align_corners=False)
        out[f"{s}x{s}"] = {
            "grid_size": s,
            "scalars": 3 * s * s,
            "psnr_mean": float(per_image_psnr(up, eval_images).mean().item()),
            "lowfreq_psnr_16_mean": float(per_image_lowfreq_psnr(up, eval_images).mean().item()),
            "rgb_mae_mean": float(per_image_mae(up, eval_images).mean().item()),
        }
    return out
