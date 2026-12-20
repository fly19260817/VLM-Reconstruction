"""SmolVLM-256M-Instruct wrapper: download, vision feature caching, and manual LLM forward."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

from .config import (
    DEFAULT_MODEL_ID,
    NUM_VISION_TOKENS,
    QUERY_INIT_OFFSET,
    VISION_INPUT_SIZE,
    VLM_HIDDEN_SIZE,
)
from .utils import resolve_dtype, save_json


def download_smolvlm(
    model_dir: str | Path,
    model_id: str = DEFAULT_MODEL_ID,
) -> Path:
    """Download SmolVLM-256M-Instruct snapshot locally."""
    from huggingface_hub import snapshot_download

    model_dir = Path(model_dir)
    if model_dir.exists() and (model_dir / "config.json").exists():
        return model_dir

    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=model_id, local_dir=str(model_dir))
    return model_dir


def resolve_model_source(model_dir: str | Path, model_id: str = DEFAULT_MODEL_ID) -> str:
    model_path = Path(model_dir)
    if model_path.exists() and (model_path / "config.json").exists():
        return str(model_path)
    return model_id


def load_smolvlm_and_processor(
    model_source: str,
    device: torch.device,
    precision: str = "bf16",
):
    """Load frozen SmolVLM-256M-Instruct and its AutoProcessor."""
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM

    dtype = resolve_dtype(device, precision)
    processor = AutoProcessor.from_pretrained(model_source)
    model = AutoVLM.from_pretrained(model_source, torch_dtype=dtype)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, processor


def get_text_model(vlm_model: nn.Module) -> nn.Module:
    """Retrieve the underlying SmolLM text backbone without lm_head."""
    if hasattr(vlm_model, "model") and hasattr(vlm_model.model, "text_model"):
        return vlm_model.model.text_model
    if hasattr(vlm_model, "text_model"):
        return vlm_model.text_model
    raise AttributeError("Could not locate `text_model` on the loaded SmolVLM instance.")


def get_embed_tokens(vlm_model: nn.Module) -> nn.Embedding:
    text_model = get_text_model(vlm_model)
    if hasattr(text_model, "embed_tokens"):
        return text_model.embed_tokens
    return text_model.get_input_embeddings()


def _extract_image_feature_tensor(
    raw_output: Any,
    batch_size: int,
    vlm_model: nn.Module | None = None,
) -> torch.Tensor:
    if isinstance(raw_output, torch.Tensor):
        feats = raw_output
    elif hasattr(raw_output, "pooler_output") and raw_output.pooler_output is not None:
        feats = raw_output.pooler_output
    elif isinstance(raw_output, (tuple, list)):
        feats = raw_output[0]
    elif hasattr(raw_output, "last_hidden_state"):
        feats = raw_output.last_hidden_state
    else:
        raise TypeError(f"Unexpected get_image_features output type: {type(raw_output)}")

    if isinstance(feats, (tuple, list)):
        feats = torch.cat([t.reshape(-1, t.shape[-1]) for t in feats], dim=0)

    # If we received raw vision encoder hidden states (e.g. B, 1024, 768), run connector
    if feats.shape[-1] != VLM_HIDDEN_SIZE and vlm_model is not None:
        connector = None
        if hasattr(vlm_model, "model") and hasattr(vlm_model.model, "connector"):
            connector = vlm_model.model.connector
        elif hasattr(vlm_model, "connector"):
            connector = vlm_model.connector
        if connector is not None:
            feats = connector(feats)

    if (
        feats.shape[-1] == VLM_HIDDEN_SIZE
        and feats.numel() == batch_size * NUM_VISION_TOKENS * VLM_HIDDEN_SIZE
    ):
        feats = feats.reshape(batch_size, NUM_VISION_TOKENS, VLM_HIDDEN_SIZE)

    if feats.shape != (batch_size, NUM_VISION_TOKENS, VLM_HIDDEN_SIZE):
        raise ValueError(
            f"Expected vision features shape {(batch_size, NUM_VISION_TOKENS, VLM_HIDDEN_SIZE)}, "
            f"got {tuple(feats.shape)}"
        )
    return feats


def _prepare_single_view_512_pil(images_u8: torch.Tensor) -> list[Image.Image]:
    """Convert uint8 CHW (B, 3, 96, 96) batch to 512x512 bicubic PIL images."""
    pils: list[Image.Image] = []
    arr_hwc = images_u8.permute(0, 2, 3, 1).cpu().numpy()
    for i in range(arr_hwc.shape[0]):
        img = Image.fromarray(arr_hwc[i], mode="RGB")
        img = img.resize((VISION_INPUT_SIZE, VISION_INPUT_SIZE), Image.Resampling.BICUBIC)
        pils.append(img)
    return pils


@torch.no_grad()
def extract_and_cache_vision_features(
    splits_payload: dict[str, Any],
    model_source: str,
    cache_dir: str | Path,
    device: torch.device,
    precision: str = "bf16",
    batch_size: int = 32,
) -> Path:
    """Precompute and cache 64x576 vision+connector embeddings for train/val/holdout."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / "vision_features.pt"
    if out_path.exists():
        return out_path

    model, processor = load_smolvlm_and_processor(model_source, device=device, precision=precision)
    image_processor = processor.image_processor
    dtype = resolve_dtype(device, precision)

    t0 = time.perf_counter()
    result: dict[str, Any] = {
        "model_source": model_source,
        "vision_input_size": VISION_INPUT_SIZE,
        "num_vision_tokens": NUM_VISION_TOKENS,
        "hidden_size": VLM_HIDDEN_SIZE,
    }

    for split_name in ("train", "val", "holdout"):
        imgs_u8: torch.Tensor = splits_payload[f"{split_name}_images"]
        n = imgs_u8.shape[0]
        chunks: list[torch.Tensor] = []

        for start in tqdm(range(0, n, batch_size), desc=f"Vision cache ({split_name})"):
            batch_u8 = imgs_u8[start : start + batch_size]
            pil_batch = _prepare_single_view_512_pil(batch_u8)

            try:
                proc_out = image_processor(
                    images=pil_batch,
                    do_image_splitting=False,
                    return_tensors="pt",
                )
            except TypeError:
                proc_out = image_processor(images=pil_batch, return_tensors="pt")

            pixel_values = proc_out["pixel_values"].to(device=device, dtype=dtype)
            pixel_attention_mask = proc_out.get("pixel_attention_mask")
            if pixel_attention_mask is not None:
                pixel_attention_mask = pixel_attention_mask.to(device=device)

            if hasattr(model, "get_image_features"):
                raw = model.get_image_features(
                    pixel_values=pixel_values,
                    pixel_attention_mask=pixel_attention_mask,
                )
            elif hasattr(model, "model") and hasattr(model.model, "get_image_features"):
                raw = model.model.get_image_features(
                    pixel_values=pixel_values,
                    pixel_attention_mask=pixel_attention_mask,
                )
            else:
                raise AttributeError("Loaded SmolVLM model has no `get_image_features` method.")

            feats = _extract_image_feature_tensor(raw, batch_size=len(pil_batch), vlm_model=model)
            chunks.append(feats.to(dtype=torch.bfloat16 if dtype == torch.bfloat16 else torch.float16).cpu())

        result[f"{split_name}_vision_features"] = torch.cat(chunks, dim=0)

    elapsed = time.perf_counter() - t0
    result["vision_cache_seconds"] = elapsed
    torch.save(result, out_path)
    save_json(
        cache_dir / "vision_cache_meta.json",
        {
            "model_source": model_source,
            "vision_cache_seconds": round(elapsed, 3),
            "shapes": {
                s: list(result[f"{s}_vision_features"].shape) for s in ("train", "val", "holdout")
            },
        },
    )
    return out_path


def load_vision_features(cache_dir: str | Path) -> dict[str, Any]:
    path = Path(cache_dir) / "vision_features.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Vision feature cache not found at {path}. Run `python pilot.py prepare` first."
        )
    return torch.load(path, map_location="cpu", weights_only=False)


def pool_vision_features_2x2(vision_features: torch.Tensor) -> torch.Tensor:
    """2x2 mean pool of 8x8 visual grid (B, 64, 576) -> 4x4 (B, 16, 576)."""
    bsz, n_tok, dim = vision_features.shape
    if n_tok != NUM_VISION_TOKENS:
        raise ValueError(f"Expected {NUM_VISION_TOKENS} visual tokens, got {n_tok}")
    grid = vision_features.view(bsz, 8, 8, dim)
    pooled = grid.view(bsz, 4, 2, 4, 2, dim).mean(dim=(2, 4))
    return pooled.reshape(bsz, 16, dim)


class SmolVLMQueryEncoder(nn.Module):
    """Manually constructs [BOS, <fake>, <global-img>, 64 vision, <fake>, K queries]
    and runs the frozen SmolLM text backbone to read the final K hidden states.
    """

    def __init__(
        self,
        vlm_model: nn.Module,
        processor: Any,
        num_queries: int = 16,
        trainable_queries: bool = True,
        layer_index: int = -1,
        query_init_offset: int = QUERY_INIT_OFFSET,
    ) -> None:
        super().__init__()
        self.text_model = get_text_model(vlm_model)
        for p in self.text_model.parameters():
            p.requires_grad = False
        self.text_model.eval()

        embed_tokens = get_embed_tokens(vlm_model)
        tokenizer = processor.tokenizer

        bos_id = tokenizer.bos_token_id
        if bos_id is None:
            bos_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        fake_id = tokenizer.convert_tokens_to_ids("<fake_token_around_image>")
        global_id = tokenizer.convert_tokens_to_ids("<global-img>")

        prefix_ids = [tid for tid in (bos_id, fake_id, global_id) if tid is not None and tid >= 0]
        suffix_ids = [tid for tid in (fake_id,) if tid is not None and tid >= 0]
        if not prefix_ids or not suffix_ids:
            raise ValueError(
                f"Failed to resolve SmolVLM boundary tokens: bos={bos_id}, fake={fake_id}, global={global_id}"
            )

        with torch.no_grad():
            dev = embed_tokens.weight.device
            prefix_emb = embed_tokens(torch.tensor(prefix_ids, dtype=torch.long, device=dev))
            suffix_emb = embed_tokens(torch.tensor(suffix_ids, dtype=torch.long, device=dev))
            init_q = (
                embed_tokens.weight[query_init_offset : query_init_offset + num_queries]
                .detach()
                .clone()
                .to(dtype=torch.float32)
            )

        self.num_queries = num_queries
        self.layer_index = layer_index
        self.num_layers = int(getattr(self.text_model.config, "num_hidden_layers", 30))
        self.prefix_ids = prefix_ids
        self.suffix_ids = suffix_ids

        self.register_buffer("prefix_embeds", prefix_emb.detach().clone(), persistent=False)
        self.register_buffer("suffix_embeds", suffix_emb.detach().clone(), persistent=False)
        self.queries = nn.Parameter(init_q, requires_grad=trainable_queries)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen LLM strictly in eval mode (no dropout / norm updates).
        self.text_model.eval()
        return self

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """Forward visual tokens (B, 64, 576) -> query hidden states (B, K, 576)."""
        bsz = vision_features.shape[0]
        llm_dtype = self.prefix_embeds.dtype

        prefix = self.prefix_embeds.unsqueeze(0).expand(bsz, -1, -1)
        vis = vision_features.to(dtype=llm_dtype)
        suffix = self.suffix_embeds.unsqueeze(0).expand(bsz, -1, -1)
        q = self.queries.to(dtype=llm_dtype).unsqueeze(0).expand(bsz, -1, -1)

        inputs_embeds = torch.cat([prefix, vis, suffix, q], dim=1)
        attention_mask = torch.ones(
            (bsz, inputs_embeds.shape[1]),
            dtype=torch.long,
            device=inputs_embeds.device,
        )

        want_intermediate = (
            self.layer_index > 0 and self.layer_index < self.num_layers
        )
        outputs = self.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=want_intermediate,
            return_dict=True,
        )

        if want_intermediate:
            hidden = outputs.hidden_states[self.layer_index]
        else:
            hidden = outputs.last_hidden_state

        return hidden[:, -self.num_queries :, :].to(dtype=torch.float32)


@torch.no_grad()
def extract_and_cache_fixed_query_outputs(
    vision_cache: dict[str, Any],
    model_source: str,
    cache_dir: str | Path,
    device: torch.device,
    num_queries: int = 16,
    layer_index: int = -1,
    precision: str = "bf16",
    batch_size: int = 32,
) -> tuple[dict[str, torch.Tensor], float]:
    """Cache frozen LLM outputs for fixed queries (avoids running LLM every step)."""
    layer_tag = f"L{layer_index}" if layer_index > 0 else "Llast"
    cache_path = Path(cache_dir) / f"fixed_query_outputs_q{num_queries}_{layer_tag}.pt"
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return payload["outputs"], float(payload.get("cache_seconds", 0.0))

    t0 = time.perf_counter()
    vlm_model, processor = load_smolvlm_and_processor(
        model_source, device=device, precision=precision
    )
    query_encoder = SmolVLMQueryEncoder(
        vlm_model=vlm_model,
        processor=processor,
        num_queries=num_queries,
        trainable_queries=False,
        layer_index=layer_index,
    ).to(device)
    query_encoder.eval()

    outputs_by_split: dict[str, torch.Tensor] = {}
    for split_name in ("train", "val", "holdout"):
        vis = vision_cache[f"{split_name}_vision_features"]
        chunks: list[torch.Tensor] = []
        for start in tqdm(range(0, vis.shape[0], batch_size), desc=f"Fixed LLM cache ({split_name})"):
            batch_vis = vis[start : start + batch_size].to(device=device)
            out = query_encoder(batch_vis)
            chunks.append(out.to(dtype=torch.float16).cpu())
        outputs_by_split[split_name] = torch.cat(chunks, dim=0)

    elapsed = time.perf_counter() - t0
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "outputs": outputs_by_split,
            "cache_seconds": elapsed,
            "num_queries": num_queries,
            "layer_index": layer_index,
        },
        cache_path,
    )
    return outputs_by_split, elapsed


@torch.no_grad()
def extract_and_cache_llm_image_positions(
    vision_cache: dict[str, Any],
    model_source: str,
    cache_dir: str | Path,
    device: torch.device,
    num_queries: int = 16,
    layer_index: int = -1,
    precision: str = "bf16",
    batch_size: int = 32,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Stage 5.1 (H16): Extract the 64 original image positions after frozen LLM layers.

    Also performs a causal-mask invariance check by replacing queries with random noise
    on a test batch and confirming the 64 image-position outputs do not change.
    """
    layer_tag = f"L{layer_index}" if layer_index > 0 else "Llast"
    cache_path = Path(cache_dir) / f"llm_image_positions_{layer_tag}.pt"
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return payload["outputs"], payload["meta"]

    t0 = time.perf_counter()
    vlm_model, processor = load_smolvlm_and_processor(
        model_source, device=device, precision=precision
    )
    query_encoder = SmolVLMQueryEncoder(
        vlm_model=vlm_model,
        processor=processor,
        num_queries=num_queries,
        trainable_queries=False,
        layer_index=layer_index,
    ).to(device)
    query_encoder.eval()

    prefix_len = len(query_encoder.prefix_ids)
    want_intermediate = (
        layer_index > 0 and layer_index < query_encoder.num_layers
    )

    def _forward_image_positions(vis_batch: torch.Tensor, custom_queries: torch.Tensor | None = None) -> torch.Tensor:
        bsz = vis_batch.shape[0]
        llm_dtype = query_encoder.prefix_embeds.dtype
        prefix = query_encoder.prefix_embeds.unsqueeze(0).expand(bsz, -1, -1)
        vis = vis_batch.to(device=device, dtype=llm_dtype)
        suffix = query_encoder.suffix_embeds.unsqueeze(0).expand(bsz, -1, -1)
        q_src = query_encoder.queries if custom_queries is None else custom_queries
        q = q_src.to(device=device, dtype=llm_dtype).unsqueeze(0).expand(bsz, -1, -1)
        inputs_embeds = torch.cat([prefix, vis, suffix, q], dim=1)
        attention_mask = torch.ones((bsz, inputs_embeds.shape[1]), dtype=torch.long, device=device)
        outputs = query_encoder.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=want_intermediate,
            return_dict=True,
        )
        hidden = outputs.hidden_states[layer_index] if want_intermediate else outputs.last_hidden_state
        return hidden[:, prefix_len : prefix_len + NUM_VISION_TOKENS, :].to(dtype=torch.float32)

    # Causal mask invariance check: swap queries with random vectors and verify image positions are unchanged
    test_vis = vision_cache["val_vision_features"][:4]
    out_orig = _forward_image_positions(test_vis)
    rand_q = torch.randn_like(query_encoder.queries) * 2.0
    out_rand = _forward_image_positions(test_vis, custom_queries=rand_q)
    causal_max_diff = float((out_orig - out_rand).abs().max().item())

    outputs_by_split: dict[str, torch.Tensor] = {}
    for split_name in ("train", "val", "holdout"):
        vis = vision_cache[f"{split_name}_vision_features"]
        chunks: list[torch.Tensor] = []
        for start in tqdm(
            range(0, vis.shape[0], batch_size),
            desc=f"H16 LLM image positions ({split_name}, {layer_tag})",
        ):
            out = _forward_image_positions(vis[start : start + batch_size])
            chunks.append(out.to(dtype=torch.bfloat16 if precision == "bf16" else torch.float16).cpu())
        outputs_by_split[split_name] = torch.cat(chunks, dim=0)

    elapsed = time.perf_counter() - t0
    meta = {
        "layer_index": layer_index,
        "layer_tag": layer_tag,
        "prefix_len": prefix_len,
        "num_vision_tokens": NUM_VISION_TOKENS,
        "causal_mask_max_abs_diff": causal_max_diff,
        "cache_seconds": round(elapsed, 3),
    }
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    torch.save({"outputs": outputs_by_split, "meta": meta}, cache_path)
    return outputs_by_split, meta
