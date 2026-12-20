"""Experiment configuration constants and dataclasses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# Fixed experiment constants from 单卡实验设计与初测.md
DEFAULT_MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
DEFAULT_DATASET_ID = "tanganke/stl10"
DEFAULT_SPLIT_SEED = 1138
DEFAULT_TRAIN_PER_CLASS = 400
DEFAULT_VAL_PER_CLASS = 50
DEFAULT_HOLDOUT_PER_CLASS = 50
NUM_CLASSES = 10
IMAGE_SIZE = 96
VISION_INPUT_SIZE = 512
NUM_VISION_TOKENS = 64  # 8x8 grid
VLM_HIDDEN_SIZE = 576
VLM_NUM_LAYERS = 30
QUERY_INIT_OFFSET = 1000  # embed_tokens.weight[1000 : 1000 + num_queries]

DEFAULT_SEED = 17
MULTI_SEEDS = (17, 23, 41)
BOOTSTRAP_RESAMPLES = 4000
RGB_8X8_REF_PSNR = 17.49


@dataclass
class TrainConfig:
    """Hyperparameters for pilot and diagnostic training runs."""

    mode: str = "full"  # full | fixed | pool | pool64 | free_latent
    decoder_type: str = "transformer"  # transformer | conv
    num_queries: int = 16
    bottleneck_dim: int = 64
    layer_index: int = -1  # -1 = last layer (30); or 10, 20, 30 (1-indexed LLM layer)
    seed: int = DEFAULT_SEED
    steps: int = 1000
    batch_size: int = 32
    decoder_lr: float = 5e-4
    query_lr: float = 2e-3
    weight_decay: float = 0.01
    warmup_steps: int = 50
    grad_clip: float = 1.0
    precision: str = "bf16"  # bf16 | fp16 | fp32
    eval_split: str = "val"  # val | holdout
    overfit_n: int = 0  # >0 enables N-image overfit ceiling test (e.g. 32)
    run_name: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_project_paths(work_dir: str | Path = "artifacts") -> dict[str, Path]:
    """Return standardized directories for datasets, models, caches, and runs."""
    base = Path(work_dir).resolve()
    paths = {
        "work_dir": base,
        "data_dir": base / "data",
        "model_dir": base / "models" / "SmolVLM-256M-Instruct",
        "cache_dir": base / "cache",
        "runs_dir": base / "runs",
        "outputs_dir": base / "outputs",
    }
    return paths
