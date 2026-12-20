"""Qwen3-VL-4B-Instruct wrapper preserving native mRoPE, DeepStack, and causal Query path."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

from .data import uint8_chw_to_pil_256
from .models import QWEN_HIDDEN_SIZE

QWEN3_VL_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
FIXED_PROMPT = (
    "Reconstruct the input image as accurately as possible. "
    "Preserve its colors, shapes and spatial details."
)


def load_qwen3_vl(
    model_id: str = QWEN3_VL_MODEL_ID,
    device: torch.device | None = None,
    gradient_checkpointing: bool = False,
):
    """Load frozen Qwen3-VL-4B-Instruct in BF16 and eval mode."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    if gradient_checkpointing:
        model.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model, processor


def pool_8x8_to_4x4(feats_64: torch.Tensor) -> torch.Tensor:
    """Spatial 2x2 mean pool on (B, 64, D) -> (B, 8, 8, D) -> (B, 4, 4, D) -> (B, 16, D)."""
    bsz, n_tok, dim = feats_64.shape
    if n_tok != 64:
        raise ValueError(f"Expected 64 visual tokens (8x8), got {n_tok}")
    grid = feats_64.view(bsz, 8, 8, dim)
    return grid.view(bsz, 4, 2, 4, 2, dim).mean(dim=(2, 4)).reshape(bsz, 16, dim)


def init_query_table(num_queries: int = 16, hidden_size: int = QWEN_HIDDEN_SIZE, seed: int = 17) -> torch.Tensor:
    """Section 3.2: N(0, 0.02) independent normal initialization."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((num_queries, hidden_size), generator=gen, dtype=torch.float32) * 0.02


class Qwen3VLQueryWrapper(nn.Module):
    """Manages fixed template prefix, native 3D mRoPE, DeepStack injection, and 16 Query tokens."""

    def __init__(
        self,
        vlm_model,
        processor,
        init_queries: torch.Tensor,
        trainable_queries: bool = True,
    ) -> None:
        super().__init__()
        self.vlm_model = vlm_model
        self.inner = vlm_model.model
        self.language_model = vlm_model.model.language_model
        self.processor = processor
        self.num_queries = init_queries.shape[0]

        for p in self.vlm_model.parameters():
            p.requires_grad = False
        self.vlm_model.eval()

        # Build canonical single-image template for 256x256 RGB
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": FIXED_PROMPT},
                ],
            }
        ]
        self.rendered_template = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        # Probe canonical shapes on a dummy 256x256 image
        dummy_pil = Image.new("RGB", (256, 256), color=(128, 128, 128))
        proc_out = processor(text=[self.rendered_template], images=[dummy_pil], return_tensors="pt")
        prefix_ids = proc_out["input_ids"]  # (1, L_prefix)
        grid_thw = proc_out["image_grid_thw"]  # (1, 3)
        if tuple(grid_thw[0].tolist()) != (1, 16, 16):
            raise ValueError(f"Expected image_grid_thw=(1, 16, 16), got {grid_thw.tolist()}")

        image_token_id = vlm_model.config.image_token_id
        img_mask_1d = (prefix_ids[0] == image_token_id)
        num_img_pos = int(img_mask_1d.sum().item())
        if num_img_pos != 64:
            raise ValueError(f"Expected 64 image placeholder tokens, got {num_img_pos}")

        # Build full_input_ids (prefix + 16 non-image dummy text tokens) for native mRoPE
        dummy_text_id = processor.tokenizer.eos_token_id
        if dummy_text_id is None or dummy_text_id == image_token_id:
            dummy_text_id = 0
        q_dummy_ids = torch.full((1, self.num_queries), dummy_text_id, dtype=torch.long)
        full_input_ids = torch.cat([prefix_ids, q_dummy_ids], dim=1)  # (1, L_total)
        full_attn_mask = torch.ones_like(full_input_ids)

        # mm_token_type_ids: 1 for image tokens, 0 for text/boundary/query tokens
        full_mm_type = torch.zeros_like(full_input_ids, dtype=torch.int32)
        full_mm_type[0, : prefix_ids.shape[1]] = img_mask_1d.to(torch.int32)

        dev = next(self.vlm_model.parameters()).device
        with torch.no_grad():
            prefix_embeds_base = self.inner.get_input_embeddings()(prefix_ids.to(dev))  # (1, L_prefix, 2560)
            pos_ids_1 = self.inner.compute_3d_position_ids(
                input_ids=full_input_ids.to(dev),
                image_grid_thw=grid_thw.to(dev),
                inputs_embeds=None,
                attention_mask=full_attn_mask.to(dev),
                cache=None,
                mm_token_type_ids=full_mm_type.to(dev),
            )  # (3, 1, L_total)

        visual_pos_mask_1 = torch.zeros((1, full_input_ids.shape[1]), dtype=torch.bool, device=dev)
        visual_pos_mask_1[0, : prefix_ids.shape[1]] = img_mask_1d.to(dev)

        query_pos_mask_1 = torch.zeros((1, full_input_ids.shape[1]), dtype=torch.bool, device=dev)
        query_pos_mask_1[0, -self.num_queries :] = True

        assert not bool((visual_pos_mask_1 & query_pos_mask_1).any().item()), "Visual & Query masks overlap!"

        self.prefix_len = int(prefix_ids.shape[1])
        self.total_len = int(full_input_ids.shape[1])
        self.register_buffer("prefix_embeds_base", prefix_embeds_base.detach().clone(), persistent=False)
        self.register_buffer("position_ids_1", pos_ids_1.detach().clone(), persistent=False)
        self.register_buffer("visual_pos_mask_1", visual_pos_mask_1.detach().clone(), persistent=False)
        self.register_buffer("query_pos_mask_1", query_pos_mask_1.detach().clone(), persistent=False)

        self.queries = nn.Parameter(init_queries.detach().clone().to(device=dev, dtype=torch.float32), requires_grad=trainable_queries)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vlm_model.eval()
        return self

    @torch.no_grad()
    def encode_vision_batch(self, images_u8: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run frozen Qwen3-VL vision tower + Merger + DeepStack on uint8 (B, 3, 32, 32)."""
        dev = self.prefix_embeds_base.device
        pils = uint8_chw_to_pil_256(images_u8)
        bsz = len(pils)
        proc_out = self.processor(
            text=[self.rendered_template] * bsz,
            images=pils,
            return_tensors="pt",
        )
        pv = proc_out["pixel_values"].to(device=dev, dtype=torch.bfloat16)
        grid_thw = proc_out["image_grid_thw"].to(device=dev)
        vis_out = self.inner.get_image_features(pv, grid_thw, return_dict=True)
        img_embeds = torch.cat(list(vis_out.pooler_output), dim=0).view(bsz, 64, QWEN_HIDDEN_SIZE)
        ds_list = [
            torch.cat(list(ds), dim=0).view(bsz, 64, QWEN_HIDDEN_SIZE)
            for ds in vis_out.deepstack_features
        ]
        return img_embeds, ds_list

    def forward_from_vision(
        self,
        image_embeds: torch.Tensor,
        deepstack_list: list[torch.Tensor],
        return_image_positions: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run 36-layer frozen LLM with native mRoPE & DeepStack; return (B, 16, 2560) Query states."""
        bsz = image_embeds.shape[0]
        dev = self.prefix_embeds_base.device
        llm_dtype = self.prefix_embeds_base.dtype

        prefix = self.prefix_embeds_base.expand(bsz, -1, -1).clone()
        img_mask_prefix = self.visual_pos_mask_1[:, : self.prefix_len].expand(bsz, -1)
        prefix[img_mask_prefix] = image_embeds.to(device=dev, dtype=llm_dtype).reshape(-1, QWEN_HIDDEN_SIZE)

        q = self.queries.to(dtype=llm_dtype).unsqueeze(0).expand(bsz, -1, -1)
        inputs_embeds = torch.cat([prefix, q], dim=1)

        attention_mask = torch.ones((bsz, self.total_len), dtype=torch.long, device=dev)
        position_ids = self.position_ids_1.expand(-1, bsz, -1).contiguous()
        visual_pos_masks = self.visual_pos_mask_1.expand(bsz, -1).contiguous()
        ds_flat = [ds.to(device=dev, dtype=llm_dtype).reshape(-1, QWEN_HIDDEN_SIZE) for ds in deepstack_list]

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=ds_flat,
            use_cache=False,
            return_dict=True,
        )
        last_h = outputs.last_hidden_state  # (B, L_total, 2560)
        q_mask = self.query_pos_mask_1.expand(bsz, -1)
        q_out = last_h[q_mask].view(bsz, self.num_queries, QWEN_HIDDEN_SIZE)

        if return_image_positions:
            img_out = last_h[visual_pos_masks].view(bsz, 64, QWEN_HIDDEN_SIZE)
            return q_out, img_out
        return q_out

    def forward_online(
        self,
        images_u8: torch.Tensor,
        return_image_positions: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        img_embeds, ds_list = self.encode_vision_batch(images_u8)
        return self.forward_from_vision(img_embeds, ds_list, return_image_positions=return_image_positions)


@torch.no_grad()
def extract_and_cache_split_features(
    wrapper: Qwen3VLQueryWrapper,
    images_u8: torch.Tensor,
    cache_path: Path,
    batch_size: int = 16,
    save_deepstack: bool = True,
) -> dict[str, Any]:
    """Single-pass extraction for B (16x2560), C0 (16x2560), E (16x2560), and optionally vision+DeepStack."""
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    n = images_u8.shape[0]
    b_list, c0_list, e_list = [], [], []
    vis_list: list[torch.Tensor] = []
    ds_lists: list[list[torch.Tensor]] = [[], [], []]

    wrapper.eval()
    for start in tqdm(range(0, n, batch_size), desc=f"Qwen3-VL cache ({cache_path.stem})"):
        end = min(start + batch_size, n)
        img_emb, ds_list = wrapper.encode_vision_batch(images_u8[start:end])
        q_out, llm_img = wrapper.forward_from_vision(img_emb, ds_list, return_image_positions=True)

        b_list.append(pool_8x8_to_4x4(img_emb.to(torch.float32)).to(torch.bfloat16).cpu())
        c0_list.append(q_out.to(torch.bfloat16).cpu())
        e_list.append(pool_8x8_to_4x4(llm_img.to(torch.float32)).to(torch.bfloat16).cpu())
        if save_deepstack:
            vis_list.append(img_emb.to(torch.bfloat16).cpu())
            for k in range(3):
                ds_lists[k].append(ds_list[k].to(torch.bfloat16).cpu())

    payload: dict[str, Any] = {
        "b_feats": torch.cat(b_list, dim=0),   # (N, 16, 2560) bf16
        "c0_feats": torch.cat(c0_list, dim=0), # (N, 16, 2560) bf16
        "e_feats": torch.cat(e_list, dim=0),   # (N, 16, 2560) bf16
        "cache_seconds": round(time.perf_counter() - t0, 2),
        "prefix_len": wrapper.prefix_len,
        "total_len": wrapper.total_len,
    }
    if save_deepstack:
        payload["vis_64"] = torch.cat(vis_list, dim=0)
        payload["ds_0"] = torch.cat(ds_lists[0], dim=0)
        payload["ds_1"] = torch.cat(ds_lists[1], dim=0)
        payload["ds_2"] = torch.cat(ds_lists[2], dim=0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


@torch.no_grad()
def extract_and_cache_multilayer_features(
    wrapper: Qwen3VLQueryWrapper,
    images_u8: torch.Tensor,
    cache_path: Path,
    layers: tuple[int, ...] = (9, 18, 27, 36),
    batch_size: int = 16,
) -> dict[str, Any]:
    """Section 10.1 & 3.2: single-pass extraction of Query (16x2560) and pooled image-pos (16x2560)
    at layers 9, 18, 27, 36 (pre-final-RMSNorm) plus 36_post (after final RMSNorm).
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    n = images_u8.shape[0]
    dev = wrapper.prefix_embeds_base.device
    llm_dtype = wrapper.prefix_embeds_base.dtype

    keys = [f"L{l}_pre" for l in layers] + ["L36_post"]
    q_buckets: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    e_buckets: dict[str, list[torch.Tensor]] = {k: [] for k in keys}

    # Capture block-36 residual stream BEFORE final RMSNorm via forward hook on last layer
    last_layer = wrapper.language_model.layers[-1]
    captured_pre_norm: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured_pre_norm.append(h.detach())

    handle = last_layer.register_forward_hook(_hook)
    wrapper.eval()
    try:
        for start in tqdm(range(0, n, batch_size), desc=f"Qwen3-VL multilayer ({cache_path.stem})"):
            end = min(start + batch_size, n)
            img_emb, ds_list = wrapper.encode_vision_batch(images_u8[start:end])
            bsz = end - start

            prefix = wrapper.prefix_embeds_base.expand(bsz, -1, -1).clone()
            img_mask_prefix = wrapper.visual_pos_mask_1[:, : wrapper.prefix_len].expand(bsz, -1)
            prefix[img_mask_prefix] = img_emb.to(device=dev, dtype=llm_dtype).reshape(-1, QWEN_HIDDEN_SIZE)

            q = wrapper.queries.to(dtype=llm_dtype).unsqueeze(0).expand(bsz, -1, -1)
            inputs_embeds = torch.cat([prefix, q], dim=1)
            attention_mask = torch.ones((bsz, wrapper.total_len), dtype=torch.long, device=dev)
            position_ids = wrapper.position_ids_1.expand(-1, bsz, -1).contiguous()
            visual_pos_masks = wrapper.visual_pos_mask_1.expand(bsz, -1).contiguous()
            q_mask = wrapper.query_pos_mask_1.expand(bsz, -1)
            ds_flat = [ds.to(device=dev, dtype=llm_dtype).reshape(-1, QWEN_HIDDEN_SIZE) for ds in ds_list]

            captured_pre_norm.clear()
            outputs = wrapper.language_model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=ds_flat,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            hs = outputs.hidden_states  # hs[0]=embed, hs[k]=after layer k (for k<36); hs[-1]=last_hidden_state

            for l in layers:
                h_l = captured_pre_norm[0] if l == len(wrapper.language_model.layers) else hs[l]
                q_l = h_l[q_mask].view(bsz, wrapper.num_queries, QWEN_HIDDEN_SIZE)
                e_l = pool_8x8_to_4x4(h_l[visual_pos_masks].view(bsz, 64, QWEN_HIDDEN_SIZE).to(torch.float32))
                q_buckets[f"L{l}_pre"].append(q_l.to(torch.bfloat16).cpu())
                e_buckets[f"L{l}_pre"].append(e_l.to(torch.bfloat16).cpu())

            last_h = outputs.last_hidden_state
            q_buckets["L36_post"].append(last_h[q_mask].view(bsz, wrapper.num_queries, QWEN_HIDDEN_SIZE).to(torch.bfloat16).cpu())
            e_buckets["L36_post"].append(
                pool_8x8_to_4x4(last_h[visual_pos_masks].view(bsz, 64, QWEN_HIDDEN_SIZE).to(torch.float32)).to(torch.bfloat16).cpu()
            )
    finally:
        handle.remove()

    payload = {
        "keys": keys,
        "q_feats": {k: torch.cat(v, dim=0) for k, v in q_buckets.items()},
        "e_feats": {k: torch.cat(v, dim=0) for k, v in e_buckets.items()},
        "cache_seconds": round(time.perf_counter() - t0, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload
