"""Section 7 metrics: FP32 MSE, MAE, PSNR, exact 7x7 uniform-window SSIM, and 5x mismatch ratio R."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

MISMATCH_SEEDS = (101, 102, 103, 104, 105)


def compute_ssim_uniform_7x7(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact Section 7.1 SSIM: per-channel 7x7 uniform window, data_range=1.0, sample covariance (N/(N-1)).

    Matches skimage.metrics.structural_similarity(..., win_size=7, gaussian_weights=False,
    use_sample_covariance=True, data_range=1.0, channel_axis=0) on valid interior pixels.
    Returns per-image SSIM tensor of shape (N,).
    """
    x = preds.to(torch.float64)
    y = targets.to(torch.float64)
    n, c, h, w = x.shape
    win = 7
    npix = float(win * win)
    cov_norm = npix / (npix - 1.0)
    k1, k2 = 0.01, 0.03
    c1 = (k1 * 1.0) ** 2
    c2 = (k2 * 1.0) ** 2

    # Valid-mode 7x7 box filter (matches skimage default crop by pad=(win-1)//2)
    ux = F.avg_pool2d(x, kernel_size=win, stride=1, padding=0)
    uy = F.avg_pool2d(y, kernel_size=win, stride=1, padding=0)
    uxx = F.avg_pool2d(x * x, kernel_size=win, stride=1, padding=0)
    uyy = F.avg_pool2d(y * y, kernel_size=win, stride=1, padding=0)
    uxy = F.avg_pool2d(x * y, kernel_size=win, stride=1, padding=0)

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    ssim_map = num / den
    return ssim_map.mean(dim=(1, 2, 3)).to(torch.float32)


def build_five_mismatch_permutations(labels: torch.Tensor) -> list[torch.Tensor]:
    """Section 7.2: For each seed in 101..105, shuffle each class then cyclic-shift by 1 (no self-match)."""
    labels_np = labels.detach().cpu().numpy()
    perms: list[torch.Tensor] = []
    for seed in MISMATCH_SEEDS:
        rng = np.random.default_rng(seed)
        perm = np.arange(len(labels_np), dtype=np.int64)
        for cls in range(10):
            idx = np.where(labels_np == cls)[0]
            if len(idx) > 1:
                shuf = rng.permutation(idx)
                perm[shuf] = np.roll(shuf, -1)
        assert not np.any(perm == np.arange(len(labels_np))), "Self-pairing detected in mismatch perm!"
        perms.append(torch.from_numpy(perm))
    return perms


def evaluate_qwen_cifar(
    preds: torch.Tensor,
    targets: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, Any]:
    """Compute all Section 7.1 & 7.2 metrics."""
    p = preds.detach().to(dtype=torch.float32, device="cpu").clamp(0.0, 1.0)
    t = targets.detach().to(dtype=torch.float32, device="cpu").clamp(0.0, 1.0)
    lbl = labels.detach().cpu()

    mse_vec = (p - t).pow(2).mean(dim=(1, 2, 3))
    mae_vec = (p - t).abs().mean(dim=(1, 2, 3))
    psnr_vec = -10.0 * torch.log10(mse_vec.clamp_min(1e-12))
    ssim_vec = compute_ssim_uniform_7x7(p, t)

    perms = build_five_mismatch_permutations(lbl)
    mis_mses = torch.stack([(p[perm] - t).pow(2).mean(dim=(1, 2, 3)) for perm in perms], dim=0)  # (5, N)
    mis_mse_per_img = mis_mses.mean(dim=0)  # (N,)

    matched_mse_mean = float(mse_vec.mean().item())
    mismatch_mse_mean = float(mis_mse_per_img.mean().item())
    ratio_r = float(mismatch_mse_mean / matched_mse_mean) if matched_mse_mean > 0 else float("inf")

    # Win rate: strictly lower MSE = 1, tie = 0.5
    wins = (mse_vec < mis_mse_per_img).to(torch.float32) + 0.5 * (mse_vec == mis_mse_per_img).to(torch.float32)
    win_rate = float(wins.mean().item())

    per_class = {}
    lbl_np = lbl.numpy()
    for cls in range(10):
        mask = lbl_np == cls
        if mask.sum() == 0:
            continue
        c_m = float(mse_vec[mask].mean().item())
        c_mm = float(mis_mse_per_img[mask].mean().item())
        per_class[str(cls)] = {
            "psnr": round(float(psnr_vec[mask].mean().item()), 3),
            "ssim": round(float(ssim_vec[mask].mean().item()), 4),
            "ratio_r": round(c_mm / max(c_m, 1e-12), 4),
            "win_rate": round(float(wins[mask].mean().item()), 4),
        }

    return {
        "psnr": round(float(psnr_vec.mean().item()), 4),
        "ssim": round(float(ssim_vec.mean().item()), 4),
        "mae": round(float(mae_vec.mean().item()), 5),
        "mse": round(matched_mse_mean, 6),
        "mismatch_mse": round(mismatch_mse_mean, 6),
        "ratio_r": round(ratio_r, 4),
        "win_rate": round(win_rate, 4),
        "per_class": per_class,
        "per_image": {
            "psnr": psnr_vec.numpy().tolist(),
            "ssim": ssim_vec.numpy().tolist(),
            "mse": mse_vec.numpy().tolist(),
            "mae": mae_vec.numpy().tolist(),
            "mismatch_mse": mis_mse_per_img.numpy().tolist(),
        },
    }


def paired_stratified_bootstrap_2000(
    a: np.ndarray,
    b: np.ndarray,
    labels: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    groups = [np.where(lbl == c)[0] for c in sorted(np.unique(lbl))]
    n = len(diffs)
    boots = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        s = 0.0
        for g in groups:
            s += diffs[rng.choice(g, size=len(g), replace=True)].sum()
        boots[i] = s / n
    return {
        "mean_diff": round(float(diffs.mean()), 4),
        "ci_low": round(float(np.percentile(boots, 2.5)), 4),
        "ci_high": round(float(np.percentile(boots, 97.5)), 4),
    }
