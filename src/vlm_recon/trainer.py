"""Core training, evaluation, and linear-probing engine for pilot and diagnostic runs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .config import NUM_CLASSES, TrainConfig, get_project_paths
from .data import images_uint8_to_float, load_stl10_splits, sample_batch_indices
from .decoders import build_decoder
from .metrics import evaluate_reconstructions
from .utils import (
    cosine_warmup_lr_lambda,
    count_trainable_params,
    get_autocast_context,
    get_peak_memory_gib,
    reset_peak_memory,
    save_json,
    seed_everything,
)
from .vlm import (
    SmolVLMQueryEncoder,
    extract_and_cache_fixed_query_outputs,
    load_smolvlm_and_processor,
    load_vision_features,
    pool_vision_features_2x2,
    resolve_model_source,
)


def default_run_name(cfg: TrainConfig) -> str:
    if cfg.run_name:
        return cfg.run_name
    parts = [cfg.mode]
    if cfg.decoder_type != "transformer":
        parts.append(cfg.decoder_type)
    if cfg.num_queries != 16 or cfg.bottleneck_dim != 64:
        parts.append(f"q{cfg.num_queries}x{cfg.bottleneck_dim}")
    if cfg.layer_index > 0:
        parts.append(f"L{cfg.layer_index}")
    if cfg.overfit_n > 0:
        parts.append(f"overfit{cfg.overfit_n}")
    parts.append(f"s{cfg.seed}")
    if cfg.eval_split != "val":
        parts.append(cfg.eval_split)
    return "_".join(parts)


def run_experiment(
    cfg: TrainConfig,
    work_dir: str | Path = "artifacts",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute one training + evaluation run and save artifacts under runs/<run_name>/."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paths = get_project_paths(work_dir)
    run_id = default_run_name(cfg)
    run_dir = paths["runs_dir"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    splits = load_stl10_splits(paths["cache_dir"])
    vision_cache = load_vision_features(paths["cache_dir"])

    train_images_all = images_uint8_to_float(splits["train_images"])
    train_labels_all = splits["train_labels"]
    train_vis_all = vision_cache["train_vision_features"]

    if cfg.overfit_n > 0:
        # Stage 1 ceiling test: train and evaluate on the same N images (balanced prefix)
        n = min(cfg.overfit_n, train_images_all.shape[0])
        train_images = train_images_all[:n]
        train_labels = train_labels_all[:n]
        train_vis = train_vis_all[:n]
        eval_images = train_images
        eval_labels = train_labels
        eval_vis = train_vis
    else:
        train_images = train_images_all
        train_labels = train_labels_all
        train_vis = train_vis_all
        eval_images = images_uint8_to_float(splits[f"{cfg.eval_split}_images"])
        eval_labels = splits[f"{cfg.eval_split}_labels"]
        eval_vis = vision_cache[f"{cfg.eval_split}_vision_features"]

    # Determine effective token count for decoder
    if cfg.mode == "pool64":
        decoder_num_tokens = 64
    elif cfg.mode == "pool":
        decoder_num_tokens = 16
    else:
        decoder_num_tokens = cfg.num_queries

    seed_everything(cfg.seed)
    decoder = build_decoder(
        decoder_type=cfg.decoder_type,
        num_tokens=decoder_num_tokens,
        bottleneck_dim=cfg.bottleneck_dim,
        seed=cfg.seed,
    ).to(device)

    model_source = resolve_model_source(paths["model_dir"])
    query_encoder: SmolVLMQueryEncoder | None = None
    free_latents: nn.Parameter | None = None
    fixed_train_feats: torch.Tensor | None = None
    fixed_eval_feats: torch.Tensor | None = None
    extra_cache_seconds = 0.0

    # Start peak memory & wall clock after data/model setup, matching the report's convention
    # (for fixed, caching LLM outputs is included in elapsed time).
    reset_peak_memory(device)
    t_start = time.perf_counter()

    if cfg.mode == "full":
        vlm_model, processor = load_smolvlm_and_processor(
            model_source, device=device, precision=cfg.precision
        )
        query_encoder = SmolVLMQueryEncoder(
            vlm_model=vlm_model,
            processor=processor,
            num_queries=cfg.num_queries,
            trainable_queries=True,
            layer_index=cfg.layer_index,
        ).to(device)
        # Re-anchor wall clock right after model loading so timing matches report convention
        reset_peak_memory(device)
        t_start = time.perf_counter()

    elif cfg.mode == "fixed":
        fixed_outputs, extra_cache_seconds = extract_and_cache_fixed_query_outputs(
            vision_cache=vision_cache,
            model_source=model_source,
            cache_dir=paths["cache_dir"],
            device=device,
            num_queries=cfg.num_queries,
            layer_index=cfg.layer_index,
            precision=cfg.precision,
            batch_size=cfg.batch_size,
        )
        if cfg.overfit_n > 0:
            n = train_images.shape[0]
            fixed_train_feats = fixed_outputs["train"][:n]
            fixed_eval_feats = fixed_outputs["train"][:n]
        else:
            fixed_train_feats = fixed_outputs["train"]
            fixed_eval_feats = fixed_outputs[cfg.eval_split]

    elif cfg.mode == "pool":
        train_pool = pool_vision_features_2x2(train_vis.to(torch.float32))
        eval_pool = pool_vision_features_2x2(eval_vis.to(torch.float32))

    elif cfg.mode == "pool64":
        train_pool = train_vis.to(torch.float32)
        eval_pool = eval_vis.to(torch.float32)

    elif cfg.mode == "free_latent":
        if cfg.overfit_n <= 0:
            raise ValueError("mode='free_latent' is a diagnostic ceiling test; set overfit_n > 0 (e.g. 32).")
        gen = torch.Generator().manual_seed(cfg.seed)
        init_z = torch.randn(
            (train_images.shape[0], cfg.num_queries, cfg.bottleneck_dim),
            generator=gen,
            dtype=torch.float32,
        ) * 0.1
        free_latents = nn.Parameter(init_z.to(device))
        # Bottleneck projector is bypassed in free_latent mode; freeze its unused params
        for p in decoder.bottleneck.parameters():
            p.requires_grad = False
    else:
        raise ValueError(f"Unsupported mode: {cfg.mode}")

    # Build optimizer & parameter groups
    param_groups: list[dict[str, Any]] = [
        {"params": [p for p in decoder.parameters() if p.requires_grad], "lr": cfg.decoder_lr}
    ]
    if query_encoder is not None:
        param_groups.append({"params": [query_encoder.queries], "lr": cfg.query_lr})
    if free_latents is not None:
        param_groups.append({"params": [free_latents], "lr": cfg.query_lr})

    trainable_params = sum(p.numel() for g in param_groups for p in g["params"])
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_warmup_lr_lambda(step, cfg.warmup_steps, cfg.steps),
    )

    batch_schedule = sample_batch_indices(
        num_samples=train_images.shape[0],
        steps=cfg.steps,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
    )

    decoder.train()
    if query_encoder is not None:
        query_encoder.train()

    step1_query_grad_norm: float | None = None
    frozen_llm_has_no_grad: bool | None = None
    loss_history: list[float] = []

    pbar = tqdm(range(cfg.steps), desc=f"Train [{run_id}]")
    for step in pbar:
        idx = batch_schedule[step]
        target = train_images[idx].to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_context(device, cfg.precision):
            if cfg.mode == "full":
                assert query_encoder is not None
                vis_b = train_vis[idx].to(device=device)
                feats = query_encoder(vis_b)
                pred = decoder(feats)
            elif cfg.mode == "fixed":
                assert fixed_train_feats is not None
                feats = fixed_train_feats[idx].to(device=device, dtype=torch.float32)
                pred = decoder(feats)
            elif cfg.mode in ("pool", "pool64"):
                feats = train_pool[idx].to(device=device, dtype=torch.float32)
                pred = decoder(feats)
            elif cfg.mode == "free_latent":
                assert free_latents is not None
                z_b = free_latents[idx.to(device=device)]
                pred = decoder.decode_from_bottleneck(z_b)
            else:
                raise RuntimeError(f"Unexpected mode {cfg.mode}")

            loss = F.mse_loss(pred.to(torch.float32), target)

        loss.backward()

        if step == 0 and query_encoder is not None:
            q_grad = query_encoder.queries.grad
            step1_query_grad_norm = float(q_grad.norm().item()) if q_grad is not None else 0.0
            frozen_llm_has_no_grad = all(
                p.grad is None for p in query_encoder.text_model.parameters()
            )

        all_trainable = [p for g in param_groups for p in g["params"]]
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, cfg.grad_clip)

        optimizer.step()
        scheduler.step()

        loss_val = float(loss.item())
        loss_history.append(loss_val)
        if (step + 1) % 50 == 0 or step == 0 or step == cfg.steps - 1:
            pbar.set_postfix(mse=f"{loss_val:.5f}")

    # Evaluation (always last step, deterministic)
    decoder.eval()
    if query_encoder is not None:
        query_encoder.eval()

    preds_list: list[torch.Tensor] = []
    latents_list: list[torch.Tensor] = []
    n_eval = eval_images.shape[0]

    with torch.no_grad():
        for start in range(0, n_eval, cfg.batch_size):
            end = min(start + cfg.batch_size, n_eval)
            with get_autocast_context(device, cfg.precision):
                if cfg.mode == "full":
                    assert query_encoder is not None
                    feats = query_encoder(eval_vis[start:end].to(device=device))
                    z = decoder.encode_bottleneck(feats)
                    pred = decoder.decode_from_bottleneck(z)
                elif cfg.mode == "fixed":
                    assert fixed_eval_feats is not None
                    feats = fixed_eval_feats[start:end].to(device=device, dtype=torch.float32)
                    z = decoder.encode_bottleneck(feats)
                    pred = decoder.decode_from_bottleneck(z)
                elif cfg.mode in ("pool", "pool64"):
                    feats = eval_pool[start:end].to(device=device, dtype=torch.float32)
                    z = decoder.encode_bottleneck(feats)
                    pred = decoder.decode_from_bottleneck(z)
                elif cfg.mode == "free_latent":
                    assert free_latents is not None
                    z = free_latents[start:end]
                    pred = decoder.decode_from_bottleneck(z)
                else:
                    raise RuntimeError(f"Unexpected mode {cfg.mode}")

            preds_list.append(pred.to(torch.float32).cpu())
            latents_list.append(z.to(torch.float32).cpu())

    elapsed_seconds = time.perf_counter() - t_start
    peak_mem_gib = get_peak_memory_gib(device)

    preds_all = torch.cat(preds_list, dim=0)
    latents_all = torch.cat(latents_list, dim=0)
    metrics = evaluate_reconstructions(preds_all, eval_images, eval_labels)

    summary = {
        "run_id": run_id,
        "config": cfg.to_dict(),
        "trainable_params": int(trainable_params),
        "decoder_params": int(count_trainable_params(decoder)),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "extra_cache_seconds": round(extra_cache_seconds, 3),
        "peak_memory_gib": round(peak_mem_gib, 4),
        "final_train_mse": round(loss_history[-1], 6),
        "step1_query_grad_norm": (
            round(step1_query_grad_norm, 6) if step1_query_grad_norm is not None else None
        ),
        "frozen_llm_has_no_grad": frozen_llm_has_no_grad,
        "metrics": {k: v for k, v in metrics.items() if k != "per_image"},
    }

    save_json(run_dir / "summary.json", summary)
    save_json(run_dir / "per_image_metrics.json", metrics["per_image"])
    save_json(run_dir / "loss_history.json", {"mse": loss_history})

    torch.save(
        {
            "preds": preds_all.to(torch.float16),
            "latents": latents_all.to(torch.float16),
            "eval_split": cfg.eval_split,
            "overfit_n": cfg.overfit_n,
        },
        run_dir / "eval_outputs.pt",
    )

    ckpt: dict[str, Any] = {
        "config": cfg.to_dict(),
        "decoder_state_dict": decoder.state_dict(),
    }
    if query_encoder is not None:
        ckpt["queries"] = query_encoder.queries.detach().cpu()
    if free_latents is not None:
        ckpt["free_latents"] = free_latents.detach().cpu()
    torch.save(ckpt, run_dir / "checkpoint.pt")

    return summary


@torch.no_grad()
def extract_run_latents(
    run_dir: str | Path,
    work_dir: str | Path = "artifacts",
    split: str = "train",
    device: torch.device | None = None,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen bottleneck latents (N, K*D) and labels (N,) from a saved run checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(run_dir)
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    paths = get_project_paths(work_dir)
    splits = load_stl10_splits(paths["cache_dir"])
    vision_cache = load_vision_features(paths["cache_dir"])

    vis = vision_cache[f"{split}_vision_features"]
    labels = splits[f"{split}_labels"]

    decoder_num_tokens = 64 if cfg.mode == "pool64" else (16 if cfg.mode == "pool" else cfg.num_queries)
    decoder = build_decoder(
        decoder_type=cfg.decoder_type,
        num_tokens=decoder_num_tokens,
        bottleneck_dim=cfg.bottleneck_dim,
    ).to(device)
    decoder.load_state_dict(ckpt["decoder_state_dict"])
    decoder.eval()

    model_source = resolve_model_source(paths["model_dir"])
    query_encoder: SmolVLMQueryEncoder | None = None
    fixed_feats: torch.Tensor | None = None

    if cfg.mode == "full":
        vlm_model, processor = load_smolvlm_and_processor(model_source, device=device, precision=cfg.precision)
        query_encoder = SmolVLMQueryEncoder(
            vlm_model=vlm_model,
            processor=processor,
            num_queries=cfg.num_queries,
            trainable_queries=False,
            layer_index=cfg.layer_index,
        ).to(device)
        query_encoder.queries.copy_(ckpt["queries"].to(device))
        query_encoder.eval()
    elif cfg.mode == "fixed":
        fixed_outputs, _ = extract_and_cache_fixed_query_outputs(
            vision_cache=vision_cache,
            model_source=model_source,
            cache_dir=paths["cache_dir"],
            device=device,
            num_queries=cfg.num_queries,
            layer_index=cfg.layer_index,
            precision=cfg.precision,
            batch_size=batch_size,
        )
        fixed_feats = fixed_outputs[split]

    chunks: list[torch.Tensor] = []
    for start in range(0, vis.shape[0], batch_size):
        end = min(start + batch_size, vis.shape[0])
        with get_autocast_context(device, cfg.precision):
            if cfg.mode == "full":
                assert query_encoder is not None
                feats = query_encoder(vis[start:end].to(device=device))
            elif cfg.mode == "fixed":
                assert fixed_feats is not None
                feats = fixed_feats[start:end].to(device=device, dtype=torch.float32)
            elif cfg.mode == "pool":
                feats = pool_vision_features_2x2(vis[start:end].to(device=device, dtype=torch.float32))
            elif cfg.mode == "pool64":
                feats = vis[start:end].to(device=device, dtype=torch.float32)
            else:
                raise ValueError(f"Linear probe not supported for mode={cfg.mode}")
            z = decoder.encode_bottleneck(feats)
        chunks.append(z.flatten(1).to(torch.float32).cpu())

    return torch.cat(chunks, dim=0), labels


def run_linear_probe(
    run_dir: str | Path,
    work_dir: str | Path = "artifacts",
    eval_split: str = "val",
    device: torch.device | None = None,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    seed: int = 17,
) -> dict[str, Any]:
    """Stage 4 semantic evaluation: train a linear classifier on frozen bottleneck latents."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(seed)
    x_train, y_train = extract_run_latents(run_dir, work_dir=work_dir, split="train", device=device)
    x_eval, y_eval = extract_run_latents(run_dir, work_dir=work_dir, split=eval_split, device=device)

    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True).clamp_min(1e-6)
    x_train_n = ((x_train - mean) / std).to(device)
    x_eval_n = ((x_eval - mean) / std).to(device)
    y_train_d = y_train.to(device)
    y_eval_d = y_eval.to(device)

    clf = nn.Linear(x_train_n.shape[1], NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = clf(x_train_n)
        loss = F.cross_entropy(logits, y_train_d)
        loss.backward()
        opt.step()

    with torch.no_grad():
        train_acc = float((clf(x_train_n).argmax(dim=1) == y_train_d).float().mean().item())
        eval_acc = float((clf(x_eval_n).argmax(dim=1) == y_eval_d).float().mean().item())

    result = {
        "run_dir": str(run_dir),
        "eval_split": eval_split,
        "feature_dim": int(x_train.shape[1]),
        "train_acc": round(train_acc, 4),
        "eval_acc": round(eval_acc, 4),
    }
    save_json(Path(run_dir) / f"linear_probe_{eval_split}.json", result)
    return result
