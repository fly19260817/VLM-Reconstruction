"""STL-10 dataset download, stratified splitting (seed 1138), and sampling utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .config import (
    DEFAULT_DATASET_ID,
    DEFAULT_HOLDOUT_PER_CLASS,
    DEFAULT_SPLIT_SEED,
    DEFAULT_TRAIN_PER_CLASS,
    DEFAULT_VAL_PER_CLASS,
    IMAGE_SIZE,
    NUM_CLASSES,
)
from .utils import save_json


def download_stl10_train_split(
    data_dir: str | Path,
    dataset_id: str = DEFAULT_DATASET_ID,
) -> Path:
    """Download ONLY the train split of tanganke/stl10 and save to disk."""
    from datasets import load_dataset

    data_dir = Path(data_dir)
    save_path = data_dir / "stl10_train_hf"
    if save_path.exists():
        return save_path

    data_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_id, split="train")
    ds.save_to_disk(str(save_path))
    return save_path


def build_stratified_splits(
    labels: np.ndarray,
    split_seed: int = DEFAULT_SPLIT_SEED,
    train_per_class: int = DEFAULT_TRAIN_PER_CLASS,
    val_per_class: int = DEFAULT_VAL_PER_CLASS,
    holdout_per_class: int = DEFAULT_HOLDOUT_PER_CLASS,
) -> dict[str, np.ndarray]:
    """Deterministic class-stratified split: 400 train / 50 val / 50 holdout per class."""
    rng = np.random.default_rng(split_seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    holdout_idx: list[int] = []

    unique_classes = np.unique(labels)
    if len(unique_classes) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, found {len(unique_classes)}")

    for cls in sorted(unique_classes.tolist()):
        cls_indices = np.where(labels == cls)[0]
        perm = rng.permutation(cls_indices)
        need = train_per_class + val_per_class + holdout_per_class
        if len(perm) < need:
            raise ValueError(f"Class {cls} has {len(perm)} samples, need {need}")
        train_idx.extend(perm[:train_per_class].tolist())
        val_idx.extend(perm[train_per_class : train_per_class + val_per_class].tolist())
        holdout_idx.extend(
            perm[train_per_class + val_per_class : need].tolist()
        )

    return {
        "train": np.array(train_idx, dtype=np.int64),
        "val": np.array(val_idx, dtype=np.int64),
        "holdout": np.array(holdout_idx, dtype=np.int64),
    }


def _pil_to_chw_uint8(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.uint8)  # HWC
    return np.transpose(arr, (2, 0, 1))  # CHW


def prepare_stl10_tensors(
    data_dir: str | Path,
    cache_dir: str | Path,
    dataset_id: str = DEFAULT_DATASET_ID,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> Path:
    """Load downloaded STL-10 train split and persist split tensors & metadata."""
    from datasets import load_from_disk

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / "stl10_splits.pt"
    if out_path.exists():
        return out_path

    hf_path = download_stl10_train_split(data_dir, dataset_id=dataset_id)
    ds = load_from_disk(str(hf_path))

    label_col = "label" if "label" in ds.column_names else "labels"
    img_col = "image" if "image" in ds.column_names else "img"

    labels = np.array(ds[label_col], dtype=np.int64)
    splits = build_stratified_splits(labels, split_seed=split_seed)

    images_np = np.stack([_pil_to_chw_uint8(ds[i][img_col]) for i in range(len(ds))], axis=0)
    images_u8 = torch.from_numpy(images_np)  # (N, 3, 96, 96) uint8
    labels_t = torch.from_numpy(labels)

    payload: dict[str, Any] = {
        "split_seed": split_seed,
        "dataset_id": dataset_id,
        "class_names": (
            list(ds.features[label_col].names)
            if hasattr(ds.features[label_col], "names")
            else [str(i) for i in range(NUM_CLASSES)]
        ),
    }
    for split_name, idx_np in splits.items():
        idx_t = torch.from_numpy(idx_np)
        payload[f"{split_name}_indices"] = idx_t
        payload[f"{split_name}_images"] = images_u8[idx_t].clone()
        payload[f"{split_name}_labels"] = labels_t[idx_t].clone()

    torch.save(payload, out_path)
    save_json(
        cache_dir / "stl10_splits_meta.json",
        {
            "dataset_id": dataset_id,
            "split_seed": split_seed,
            "counts": {k: int(len(v)) for k, v in splits.items()},
            "class_names": payload["class_names"],
        },
    )
    return out_path


def load_stl10_splits(cache_dir: str | Path) -> dict[str, Any]:
    path = Path(cache_dir) / "stl10_splits.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared STL-10 splits not found at {path}. Run `python pilot.py prepare` first."
        )
    return torch.load(path, map_location="cpu", weights_only=False)


def images_uint8_to_float(images_u8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 (N, 3, H, W) tensor to float32 in [0, 1]."""
    return images_u8.to(dtype=torch.float32).div_(255.0)


def sample_batch_indices(
    num_samples: int,
    steps: int,
    batch_size: int,
    seed: int,
) -> torch.Tensor:
    """Deterministic with-replacement sampling schedule shared across all modes."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return torch.randint(0, num_samples, (steps, batch_size), generator=gen)


def get_first_per_class_indices(labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> list[int]:
    """Return index of the first sample of each class in predetermined split order."""
    labels_np = labels.cpu().numpy()
    selected: list[int] = []
    for cls in range(num_classes):
        matches = np.where(labels_np == cls)[0]
        if len(matches) == 0:
            raise ValueError(f"No samples found for class {cls}")
        selected.append(int(matches[0]))
    return selected
