"""Visualization helpers: predetermined 10-class validation comparison grids."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

matplotlib.use("Agg")


def save_comparison_grid(
    columns: Sequence[tuple[str, torch.Tensor]],
    indices: Sequence[int],
    row_labels: Sequence[str] | None,
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    """Save a grid where each row is a sample and each column is a method (Input, full, fixed, pool, ...)."""
    n_rows = len(indices)
    n_cols = len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 2.0 * n_rows), squeeze=False)

    for c_idx, (col_name, tensor) in enumerate(columns):
        for r_idx, sample_idx in enumerate(indices):
            ax = axes[r_idx, c_idx]
            img = tensor[sample_idx].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r_idx == 0:
                ax.set_title(col_name, fontsize=11, fontweight="bold")
            if c_idx == 0 and row_labels is not None:
                ax.set_ylabel(row_labels[r_idx], fontsize=9, rotation=0, labelpad=36, va="center")

    if title:
        fig.suptitle(title, fontsize=13, y=0.995)

    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
