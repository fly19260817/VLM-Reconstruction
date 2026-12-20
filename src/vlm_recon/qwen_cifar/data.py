"""CIFAR-10 dataset loading and exact Section 2.2 deterministic stratified splitting (seed 42)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..utils import save_json

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
SPLIT_SEED = 42


def _interleave_by_class(per_class_lists: list[list[int]]) -> list[int]:
    """Round-robin interleave across classes 0..9."""
    out: list[int] = []
    max_len = max(len(x) for x in per_class_lists)
    for i in range(max_len):
        for c in range(len(per_class_lists)):
            if i < len(per_class_lists[c]):
                out.append(per_class_lists[c][i])
    return out


def prepare_cifar10_splits(work_dir: str | Path = "artifacts_qwen") -> Path:
    """Download official CIFAR-10 and create exact P0/P1/P2/P3 manifests (PCG64, seed 42)."""
    from torchvision.datasets import CIFAR10

    base = Path(work_dir).resolve()
    data_dir = base / "data"
    cache_dir = base / "cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_path = cache_dir / "cifar10_splits.pt"
    if out_path.exists():
        return out_path

    ds_train = CIFAR10(root=str(data_dir), train=True, download=True)
    ds_test = CIFAR10(root=str(data_dir), train=False, download=True)

    # ds.data is (N, 32, 32, 3) uint8 RGB
    tr_imgs = np.asarray(ds_train.data, dtype=np.uint8)
    tr_labels = np.asarray(ds_train.targets, dtype=np.int64)
    te_imgs = np.asarray(ds_test.data, dtype=np.uint8)
    te_labels = np.asarray(ds_test.targets, dtype=np.int64)

    rng = np.random.Generator(np.random.PCG64(SPLIT_SEED))
    p2_train_per_cls: list[list[int]] = []
    p2_val_per_cls: list[list[int]] = []
    p1_train_per_cls: list[list[int]] = []
    p1_val_per_cls: list[list[int]] = []

    for cls in range(10):
        idx = np.sort(np.where(tr_labels == cls)[0])
        perm = rng.permutation(idx).tolist()
        p2_tr = perm[:1000]
        p2_va = perm[1000:1200]
        p2_train_per_cls.append(p2_tr)
        p2_val_per_cls.append(p2_va)
        p1_train_per_cls.append(p2_tr[:200])
        p1_val_per_cls.append(p2_va[:50])

    p2_train_idx = _interleave_by_class(p2_train_per_cls)
    p2_val_idx = _interleave_by_class(p2_val_per_cls)
    p1_train_idx = _interleave_by_class(p1_train_per_cls)
    p1_val_idx = _interleave_by_class(p1_val_per_cls)
    p0_train_idx = p1_train_idx[:64]
    test_idx = list(range(len(te_labels)))

    # Verify zero overlap & pixel-digest duplicates
    assert len(set(p2_train_idx).intersection(p2_val_idx)) == 0
    tr_hashes = [hashlib.md5(tr_imgs[i].tobytes()).hexdigest() for i in p2_train_idx]
    va_hashes = [hashlib.md5(tr_imgs[i].tobytes()).hexdigest() for i in p2_val_idx]
    cross_dups = len(set(tr_hashes).intersection(va_hashes))

    def _pack(imgs_hwc: np.ndarray, labels: np.ndarray, indices: list[int], prefix: str) -> dict[str, Any]:
        sub_hwc = imgs_hwc[indices]
        sub_chw = torch.from_numpy(np.transpose(sub_hwc, (0, 3, 1, 2)).copy())  # (N, 3, 32, 32) uint8
        sub_lbl = torch.from_numpy(labels[indices].copy())
        sample_ids = [f"{prefix}_{i}" for i in indices]
        return {"images": sub_chw, "labels": sub_lbl, "orig_indices": indices, "sample_ids": sample_ids}

    payload = {
        "split_seed": SPLIT_SEED,
        "class_names": list(CIFAR10_CLASSES),
        "p2_train_val_pixel_dups": cross_dups,
        "p0_train": _pack(tr_imgs, tr_labels, p0_train_idx, "train"),
        "p1_train": _pack(tr_imgs, tr_labels, p1_train_idx, "train"),
        "p1_val": _pack(tr_imgs, tr_labels, p1_val_idx, "train"),
        "p2_train": _pack(tr_imgs, tr_labels, p2_train_idx, "train"),
        "p2_val": _pack(tr_imgs, tr_labels, p2_val_idx, "train"),
        "p3_test": _pack(te_imgs, te_labels, test_idx, "test"),
    }
    torch.save(payload, out_path)
    save_json(
        cache_dir / "cifar10_splits_meta.json",
        {
            "split_seed": SPLIT_SEED,
            "counts": {k: len(payload[k]["labels"]) for k in ("p0_train", "p1_train", "p1_val", "p2_train", "p2_val", "p3_test")},
            "p2_train_val_pixel_dups": cross_dups,
            "p1_val_display_ids": payload["p1_val"]["sample_ids"][:30],
            "p2_val_display_ids": payload["p2_val"]["sample_ids"][:30],
        },
    )
    return out_path


def load_cifar10_splits(work_dir: str | Path = "artifacts_qwen") -> dict[str, Any]:
    path = Path(work_dir).resolve() / "cache" / "cifar10_splits.pt"
    if not path.exists():
        path = prepare_cifar10_splits(work_dir)
    return torch.load(path, map_location="cpu", weights_only=False)


def uint8_chw_to_pil_256(images_u8: torch.Tensor) -> list[Image.Image]:
    """Convert uint8 (B, 3, 32, 32) RGB to 256x256 bicubic PIL images."""
    hwc = images_u8.permute(0, 2, 3, 1).cpu().numpy()
    return [
        Image.fromarray(hwc[i], mode="RGB").resize((256, 256), Image.Resampling.BICUBIC)
        for i in range(hwc.shape[0])
    ]
