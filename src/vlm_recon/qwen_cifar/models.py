"""Exact Section 4.2 CNN Decoder and Section 5 Group A Autoencoder for CIFAR-10 (32x32)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN_HIDDEN_SIZE = 2560


class CifarResBlock(nn.Module):
    """Section 4.2: GroupNorm(8) -> SiLU -> Conv3x3 -> GroupNorm(8) -> SiLU -> Conv3x3 + x."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class CifarCNNDecoder(nn.Module):
    """Section 4.2 decoder: 512 -> Linear(512, 1024) -> SiLU -> 64x4x4 -> 7 ResBlocks, 3x nearest upsample -> 3x32x32."""

    def __init__(self, latent_flat_dim: int = 512) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_flat_dim, 64 * 4 * 4, bias=True)

        self.res_4_1 = CifarResBlock(64)
        self.res_4_2 = CifarResBlock(64)

        self.up_8 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True)
        self.res_8_1 = CifarResBlock(64)
        self.res_8_2 = CifarResBlock(64)

        self.up_16 = nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, bias=True)
        self.res_16_1 = CifarResBlock(32)
        self.res_16_2 = CifarResBlock(32)

        self.up_32 = nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1, bias=True)
        self.res_32_1 = CifarResBlock(16)

        self.to_rgb = nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, z_flat: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc(z_flat)).view(-1, 64, 4, 4)
        h = self.res_4_2(self.res_4_1(h))

        h = self.up_8(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.res_8_2(self.res_8_1(h))

        h = self.up_16(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.res_16_2(self.res_16_1(h))

        h = self.up_32(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.res_32_1(h)

        return torch.sigmoid(self.to_rgb(h))


class QwenReadoutModel(nn.Module):
    """Shared LayerNorm(2560) -> Linear(2560, 32) -> flatten 512 -> CifarCNNDecoder.

    Used identically by Groups B, C0, C, D, and E.
    """

    def __init__(
        self,
        num_tokens: int = 16,
        input_dim: int = QWEN_HIDDEN_SIZE,
        proj_dim: int = 32,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.input_dim = input_dim
        self.proj_dim = proj_dim
        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, proj_dim, bias=True)
        self.decoder = CifarCNNDecoder(latent_flat_dim=num_tokens * proj_dim)

    def encode_latent(self, h: torch.Tensor) -> torch.Tensor:
        """(B, 16, 2560) -> (B, 16, 32)."""
        return self.proj(self.norm(h))

    def decode_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        """(B, 16, 32) -> (B, 3, 32, 32) in [0, 1]."""
        return self.decoder(z.reshape(z.shape[0], -1))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_latent(h)
        return self.decode_from_latent(z), z


class GroupAAutoencoder(nn.Module):
    """Section 5 Group A: small CNN encoder 32x32 -> 512 -> identical CifarCNNDecoder."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=True),
            nn.SiLU(),
            CifarResBlock(16),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=True),
            nn.SiLU(),
            CifarResBlock(32),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=True),
            nn.SiLU(),
            CifarResBlock(64),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=True),
            nn.SiLU(),
            CifarResBlock(64),
        )
        self.to_latent = nn.Linear(64 * 4 * 4, 512, bias=True)
        self.decoder = CifarCNNDecoder(latent_flat_dim=512)

    def encode_latent(self, img: torch.Tensor) -> torch.Tensor:
        h = self.down3(self.down2(self.down1(self.stem(img))))
        return self.to_latent(h.flatten(1)).view(-1, 16, 32)

    def decode_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z.reshape(z.shape[0], -1))

    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_latent(img)
        return self.decode_from_latent(z), z
