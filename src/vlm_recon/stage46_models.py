"""Stage 4-6 architectures: R8-CNN, AE16, Global/Local Mix layers, and V64 variants."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IMAGE_SIZE, VLM_HIDDEN_SIZE
from .decoders import SpatialConvDecoder


class _ResBlock2d(nn.Module):
    """Two-layer 3x3 same-channel residual block with SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class R8CNNDecoder(nn.Module):
    """Stage 4.1: 8x8x3 RGB -> 1x1 conv (no LayerNorm) -> Stage 2 8x8 SpatialConvDecoder."""

    def __init__(self, bottleneck_dim: int = 64, base_channels: int = 192) -> None:
        super().__init__()
        # Per-position 1x1 conv from raw 3-channel RGB to 64 channels (no LayerNorm!)
        self.rgb_proj = nn.Conv2d(3, bottleneck_dim, kernel_size=1)
        self.decoder = SpatialConvDecoder(
            num_tokens=64,
            input_dim=VLM_HIDDEN_SIZE,
            bottleneck_dim=bottleneck_dim,
            base_channels=base_channels,
            image_size=IMAGE_SIZE,
        )
        # Unused bottleneck projector on SpatialConvDecoder
        for p in self.decoder.bottleneck.parameters():
            p.requires_grad = False

    def forward(self, rgb_8x8: torch.Tensor) -> torch.Tensor:
        # rgb_8x8: (B, 3, 8, 8)
        feat = self.rgb_proj(rgb_8x8)  # (B, 64, 8, 8)
        z = feat.flatten(2).transpose(1, 2).contiguous()  # (B, 64, 64)
        return self.decoder.decode_from_bottleneck(z)


class AE16Encoder(nn.Module):
    """Stage 4.2: Small CNN encoder 96x96 -> 48 -> 24 -> 12 -> 6 -> AdaptiveAvgPool(4) -> 64x4x4."""

    def __init__(self, bottleneck_dim: int = 64) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            _ResBlock2d(32),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            _ResBlock2d(64),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            _ResBlock2d(96),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            _ResBlock2d(128),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.to_bottleneck = nn.Conv2d(128, bottleneck_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stage1(x)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        z_grid = self.to_bottleneck(self.pool(h))  # (B, 64, 4, 4)
        return z_grid.flatten(2).transpose(1, 2).contiguous()  # (B, 16, 64)


class AE16Autoencoder(nn.Module):
    """Stage 4.2: AE16Encoder + Stage 2 4x4 SpatialConvDecoder (no skip connections)."""

    def __init__(self, bottleneck_dim: int = 64, base_channels: int = 192) -> None:
        super().__init__()
        self.encoder = AE16Encoder(bottleneck_dim=bottleneck_dim)
        self.decoder = SpatialConvDecoder(
            num_tokens=16,
            input_dim=VLM_HIDDEN_SIZE,
            bottleneck_dim=bottleneck_dim,
            base_channels=base_channels,
            image_size=IMAGE_SIZE,
        )
        for p in self.decoder.bottleneck.parameters():
            p.requires_grad = False

    def encode_bottleneck(self, img: torch.Tensor) -> torch.Tensor:
        return self.encoder(img)

    def decode_from_bottleneck(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder.decode_from_bottleneck(z)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        z = self.encode_bottleneck(img)
        return self.decode_from_bottleneck(z)


class GlobalMixLayer(nn.Module):
    """Stage 6.1: 16x64 -> flatten 1024 -> Linear(1024, 1024) -> 16x64.

    Initialized as exact identity matrix + zero bias (1,049,600 params).
    """

    def __init__(self, num_tokens: int = 16, dim: int = 64) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.dim = dim
        total = num_tokens * dim
        self.linear = nn.Linear(total, total)
        with torch.no_grad():
            nn.init.eye_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        bsz = z.shape[0]
        flat = z.reshape(bsz, -1)
        out = self.linear(flat)
        return out.view(bsz, self.num_tokens, self.dim)


class LocalMLPMixLayer(nn.Module):
    """Stage 6.1 param-matched control: per-token residual MLP 64 -> 8128 -> 64 (SiLU, zero-init out)."""

    def __init__(self, dim: int = 64, hidden_dim: int = 8128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        with torch.no_grad():
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.fc2(F.silu(self.fc1(z)))


class MixedSpatialConvDecoder(nn.Module):
    """Wraps Stage 2 SpatialConvDecoder with an optional GlobalMix or LocalMLP layer after bottleneck."""

    def __init__(
        self,
        num_tokens: int = 16,
        input_dim: int = VLM_HIDDEN_SIZE,
        bottleneck_dim: int = 64,
        mix_type: str = "none",  # none | global | local
        base_channels: int = 192,
    ) -> None:
        super().__init__()
        self.decoder = SpatialConvDecoder(
            num_tokens=num_tokens,
            input_dim=input_dim,
            bottleneck_dim=bottleneck_dim,
            base_channels=base_channels,
            image_size=IMAGE_SIZE,
        )
        self.mix_type = mix_type
        if mix_type == "global":
            self.mix: nn.Module = GlobalMixLayer(num_tokens=num_tokens, dim=bottleneck_dim)
        elif mix_type == "local":
            self.mix = LocalMLPMixLayer(dim=bottleneck_dim)
        elif mix_type == "none":
            self.mix = nn.Identity()
        else:
            raise ValueError(f"Unknown mix_type: {mix_type}")

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder.encode_bottleneck(x)

    def decode_from_bottleneck(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder.decode_from_bottleneck(self.mix(z))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode_bottleneck(x)
        return self.decode_from_bottleneck(z)
