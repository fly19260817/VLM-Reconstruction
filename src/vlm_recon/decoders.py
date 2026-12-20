"""Decoders for single-step RGB reconstruction from latent tokens.

Includes:
1. MaskedTransformerDecoder: exact baseline architecture from 单卡实验设计与初测.md
   (1,262,640 trainable params for 16x576 -> 16x64 -> 96x96 RGB).
2. SpatialConvDecoder: Stage 2 diagnostic progressive upsampling conv decoder
   supporting 4x4 (16 tokens) and 8x8 (64 tokens) spatial grids.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IMAGE_SIZE, VLM_HIDDEN_SIZE


class BottleneckProjector(nn.Module):
    """Per-token LayerNorm -> Linear -> LayerNorm bottleneck."""

    def __init__(self, input_dim: int = VLM_HIDDEN_SIZE, bottleneck_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.bottleneck_dim = bottleneck_dim
        self.in_norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, bottleneck_dim)
        self.out_norm = nn.LayerNorm(bottleneck_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.proj(self.in_norm(x)))


class MaskedTransformerDecoder(nn.Module):
    """Baseline 3-layer bidirectional Transformer patch decoder.

    Architecture (for default 16 tokens, input_dim=576, bottleneck_dim=64):
      - Per-token LayerNorm(576) -> Linear(576, 64) -> LayerNorm(64)
      - Linear(64, 192) + learned latent positional embedding (16, 192)
      - Concat with 64 learned output position tokens (64, 192)
      - 3-layer bidirectional TransformerEncoder (d_model=192, nhead=6, ff=576)
      - Final LayerNorm(192) -> Linear(192, 12*12*3) -> sigmoid -> 96x96 RGB
    Exact parameter count for (16, 576, 64): 1,262,640.
    """

    def __init__(
        self,
        num_tokens: int = 16,
        input_dim: int = VLM_HIDDEN_SIZE,
        bottleneck_dim: int = 64,
        d_model: int = 192,
        nhead: int = 6,
        dim_feedforward: int = 576,
        num_layers: int = 3,
        patch_size: int = 12,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size={image_size} must be divisible by patch_size={patch_size}")

        self.num_tokens = num_tokens
        self.input_dim = input_dim
        self.bottleneck_dim = bottleneck_dim
        self.d_model = d_model
        self.patch_size = patch_size
        self.image_size = image_size
        self.grid_size = image_size // patch_size  # 8
        self.num_patches = self.grid_size * self.grid_size  # 64

        self.bottleneck = BottleneckProjector(input_dim=input_dim, bottleneck_dim=bottleneck_dim)
        self.to_decoder = nn.Linear(bottleneck_dim, d_model)
        self.latent_pos_embed = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
        self.output_queries = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.patch_head = nn.Linear(d_model, 3 * patch_size * patch_size)

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return self.bottleneck(x)

    def decode_from_bottleneck(self, z: torch.Tensor) -> torch.Tensor:
        """Decode (B, num_tokens, bottleneck_dim) -> (B, 3, 96, 96) in [0, 1]."""
        bsz = z.shape[0]
        latent_tokens = self.to_decoder(z) + self.latent_pos_embed
        out_tokens = self.output_queries.expand(bsz, -1, -1)
        seq = torch.cat([latent_tokens, out_tokens], dim=1)
        hidden = self.transformer(seq)
        patch_hidden = self.out_norm(hidden[:, -self.num_patches :, :])
        patches = torch.sigmoid(self.patch_head(patch_hidden))

        g = self.grid_size
        p = self.patch_size
        # (B, g*g, 3*p*p) -> (B, g, g, 3, p, p) -> (B, 3, g*p, g*p)
        patches = patches.view(bsz, g, g, 3, p, p)
        img = patches.permute(0, 3, 1, 4, 2, 5).contiguous()
        return img.view(bsz, 3, self.image_size, self.image_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode_bottleneck(x)
        return self.decode_from_bottleneck(z)


class _ConvUpBlock(nn.Module):
    """Residual upsampling block: bilinear resize -> Conv3x3 -> GN -> GELU -> Conv3x3."""

    def __init__(self, in_ch: int, out_ch: int, target_size: int) -> None:
        super().__init__()
        self.target_size = target_size
        groups_in = min(8, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups_in, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups_in, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x,
            size=(self.target_size, self.target_size),
            mode="bilinear",
            align_corners=False,
        )
        residual = self.skip(x)
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(h + residual)


class SpatialConvDecoder(nn.Module):
    """Stage 2 diagnostic: progressive upsampling convolutional decoder.

    Arranges latent tokens on a 2D spatial grid (e.g. 4x4 for 16 tokens, 8x8 for 64 tokens)
    and progressively upsamples to 96x96 RGB via 12 -> 24 -> 48 -> 96 stages.
    """

    def __init__(
        self,
        num_tokens: int = 16,
        input_dim: int = VLM_HIDDEN_SIZE,
        bottleneck_dim: int = 64,
        base_channels: int = 192,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        super().__init__()
        side = int(math.isqrt(num_tokens))
        if side * side != num_tokens:
            raise ValueError(
                f"SpatialConvDecoder requires square num_tokens (e.g. 16 or 64), got {num_tokens}"
            )
        self.num_tokens = num_tokens
        self.grid_side = side
        self.input_dim = input_dim
        self.bottleneck_dim = bottleneck_dim
        self.image_size = image_size

        self.bottleneck = BottleneckProjector(input_dim=input_dim, bottleneck_dim=bottleneck_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(bottleneck_dim, base_channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, base_channels), base_channels),
            nn.GELU(),
        )
        # Progressive upsampling to 96x96: 4x4 (or 8x8) -> 12x12 -> 24x24 -> 48x48 -> 96x96
        self.up1 = _ConvUpBlock(base_channels, base_channels, target_size=12)
        self.up2 = _ConvUpBlock(base_channels, base_channels // 2, target_size=24)
        self.up3 = _ConvUpBlock(base_channels // 2, base_channels // 4, target_size=48)
        self.up4 = _ConvUpBlock(base_channels // 4, base_channels // 4, target_size=image_size)
        self.to_rgb = nn.Conv2d(base_channels // 4, 3, kernel_size=3, padding=1)

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return self.bottleneck(x)

    def decode_from_bottleneck(self, z: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, dim = z.shape
        g = self.grid_side
        feat = z.transpose(1, 2).contiguous().view(bsz, dim, g, g)
        h = self.stem(feat)
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)
        h = self.up4(h)
        return torch.sigmoid(self.to_rgb(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode_bottleneck(x)
        return self.decode_from_bottleneck(z)


def build_decoder(
    decoder_type: str,
    num_tokens: int = 16,
    input_dim: int = VLM_HIDDEN_SIZE,
    bottleneck_dim: int = 64,
    seed: int | None = None,
) -> nn.Module:
    """Build decoder with optional isolated seed so all groups share identical init weights."""
    if seed is not None:
        cpu_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    try:
        if decoder_type == "transformer":
            decoder: nn.Module = MaskedTransformerDecoder(
                num_tokens=num_tokens,
                input_dim=input_dim,
                bottleneck_dim=bottleneck_dim,
            )
        elif decoder_type == "conv":
            decoder = SpatialConvDecoder(
                num_tokens=num_tokens,
                input_dim=input_dim,
                bottleneck_dim=bottleneck_dim,
            )
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")
    finally:
        if seed is not None:
            torch.random.set_rng_state(cpu_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
    return decoder
