from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, max_groups: int = 32) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = _group_count(out_channels, 8)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_channels, eps=1e-5)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels, eps=1e-5)
        self.act = nn.SiLU()
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.conv2.bias)
        if isinstance(self.skip, nn.Conv2d):
            nn.init.kaiming_normal_(
                self.skip.weight, mode="fan_out", nonlinearity="linear"
            )
            nn.init.zeros_(self.skip.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)
        h = self.conv2(h)
        h = self.norm2(h)
        return self.act(h + self.skip(x))


class DeformationConditionEncoder(nn.Module):
    

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 64,
        channel_multipliers: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        context_dim: int = 64,
        latent_channels: int = 4,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.context_dim = context_dim
        self.latent_channels = latent_channels
        self.input_channels = in_channels + 1  

        self.input_proj = nn.Sequential(
            nn.Conv2d(self.input_channels, base_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(base_channels, 8), base_channels),
            nn.SiLU(),
        )

        self.encoders = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        self.output_channels: List[int] = []

        current_channels = base_channels
        for i, mult in enumerate(channel_multipliers):
            out_channels = base_channels * int(mult)
            blocks = nn.ModuleList()
            for j in range(num_res_blocks):
                blocks.append(
                    ResidualBlock(
                        current_channels if j == 0 else out_channels, out_channels
                    )
                )
            self.encoders.append(blocks)
            self.output_channels.append(out_channels)

            if i < len(channel_multipliers) - 1:
                self.downsamplers.append(
                    nn.Conv2d(
                        out_channels, out_channels, kernel_size=3, stride=2, padding=1
                    )
                )
            else:
                self.downsamplers.append(nn.Identity())
            current_channels = out_channels

        self.scale_layers = nn.ModuleList(
            [nn.Conv2d(ch, latent_channels if i == 0 else ch, kernel_size=1)
             for i, ch in enumerate(self.output_channels)]
        )
        self.shift_layers = nn.ModuleList(
            [nn.Conv2d(ch, latent_channels if i == 0 else ch, kernel_size=1)
             for i, ch in enumerate(self.output_channels)]
        )
        self.context_layers = nn.ModuleList(
            [nn.Conv2d(ch, context_dim, kernel_size=1) for ch in self.output_channels]
        )
        self.output_gains = nn.ParameterList(
            [
                nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
                for _ in self.output_channels
            ]
        )
        self.context_gains = nn.ParameterList(
            [
                nn.Parameter(torch.tensor(0.50, dtype=torch.float32))
                for _ in self.output_channels
            ]
        )

        for layer in (
            list(self.scale_layers)
            + list(self.shift_layers)
            + list(self.context_layers)
        ):
            nn.init.normal_(layer.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        deformation_field: torch.Tensor,
        target_sizes: Optional[List[Tuple[int, int]]] = None,
    ) -> Dict[str, List[torch.Tensor]]:
        deformation_field = torch.nan_to_num(
            deformation_field, nan=0.0, posinf=0.0, neginf=0.0
        )
        max_disp = (
            torch.abs(deformation_field)
            .amax(dim=(1, 2, 3), keepdim=True)
            .clamp(min=1e-4)
        )
        normalized = deformation_field / max_disp
        magnitude = torch.norm(deformation_field, dim=1, keepdim=True)
        x = torch.cat([normalized, magnitude], dim=1)
        x = torch.clamp(x, -8.0, 8.0)
        x = self.input_proj(x)

        scales: List[torch.Tensor] = []
        shifts: List[torch.Tensor] = []
        features: List[torch.Tensor] = []
        context_features: List[torch.Tensor] = []

        for i, (blocks, downsampler) in enumerate(
            zip(self.encoders, self.downsamplers)
        ):
            for block in blocks:
                x = block(x)

            scale = torch.tanh(self.scale_layers[i](x))
            shift = torch.tanh(self.shift_layers[i](x))
            if i > 0:
                scale = scale * self.output_gains[i]
                shift = shift * self.output_gains[i]
            context = torch.tanh(self.context_layers[i](x)) * self.context_gains[i]

            if target_sizes is not None and i < len(target_sizes):
                target_size = target_sizes[i]
                scale = F.interpolate(
                    scale, size=target_size, mode="bilinear", align_corners=False
                )
                shift = F.interpolate(
                    shift, size=target_size, mode="bilinear", align_corners=False
                )
                context = F.interpolate(
                    context, size=target_size, mode="bilinear", align_corners=False
                )

            scales.append(scale)
            shifts.append(shift)
            features.append(x)
            context_features.append(context)
            x = downsampler(x)

        return {
            "scales": scales,
            "shifts": shifts,
            "features": features,
            "context_features": context_features,
            "max_displacement": max_disp,
        }


def compute_dense_deformation_field(
    source_points: np.ndarray,
    target_points: np.ndarray,
    image_shape: Tuple[int, int],
) -> np.ndarray:
    source_points = np.asarray(source_points, dtype=np.float32)
    target_points = np.asarray(target_points, dtype=np.float32)
    h, w = image_shape
    if source_points.size == 0 or target_points.size == 0:
        return np.zeros((h, w, 2), dtype=np.float32)

    grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    displacements = target_points - source_points
    deformation = np.zeros((h, w, 2), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    avg_disp = float(np.linalg.norm(displacements, axis=1).mean() + 1e-6)
    sigma = max(12.0, avg_disp * 2.5)
    radius = max(24.0, sigma * 2.0)

    for i in range(len(source_points)):
        dx = grid_x - source_points[i, 0]
        dy = grid_y - source_points[i, 1]
        dist2 = dx * dx + dy * dy
        weight = np.exp(-dist2 / (2.0 * sigma * sigma)).astype(np.float32)
        weight[dist2 > radius * radius] = 0.0
        deformation[..., 0] += weight * displacements[i, 0]
        deformation[..., 1] += weight * displacements[i, 1]
        weight_sum += weight

    valid = weight_sum > 1e-6
    deformation[valid, 0] /= weight_sum[valid]
    deformation[valid, 1] /= weight_sum[valid]
    return deformation
