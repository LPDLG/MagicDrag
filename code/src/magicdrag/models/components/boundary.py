from __future__ import annotations
from typing import List, Optional, Sequence, Tuple
import torch
from torch import nn
import torch.nn.functional as F

from .deformation import _group_count


def boundary_noise_level(scheduler, timesteps, reference: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(timesteps):
        timesteps = torch.tensor(timesteps, device=reference.device)
    if hasattr(scheduler, "alphas_cumprod"):
        alpha = scheduler.alphas_cumprod.to(
            device=reference.device, dtype=reference.dtype
        )[timesteps.long().reshape(-1)]
        return (1.0 - alpha).clamp(0.0, 1.0).sqrt().reshape(-1, 1, 1, 1)
    if hasattr(scheduler, "sigma"):
        return scheduler.sigma(timesteps).to(reference).reshape(-1, 1, 1, 1)
    raise ValueError("The scheduler does not provide a boundary noise level")


class BoundaryLatentFusion(nn.Module):
    def __init__(
        self,
        latent_channels: int = 4,
        boundary_width: int = 16,
        feature_dim: int = 64,
        num_pyramid_levels: int = 4,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.boundary_width = boundary_width
        self.feature_dim = feature_dim
        self.num_pyramid_levels = num_pyramid_levels

        self.boundary_encoder = nn.Sequential(
            nn.Conv2d(latent_channels, feature_dim, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(feature_dim, 8), feature_dim),
            nn.SiLU(),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(feature_dim, 8), feature_dim),
            nn.SiLU(),
        )
        self.context_refine = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
                )
                for _ in range(num_pyramid_levels)
            ]
        )
        self.fusion_net = nn.Sequential(
            nn.Conv2d(
                feature_dim + latent_channels * 2, feature_dim, kernel_size=3, padding=1
            ),
            nn.SiLU(),
            nn.Conv2d(feature_dim, latent_channels, kernel_size=1),
        )
        self.attention_net = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(feature_dim // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.residual_gain = nn.Parameter(torch.tensor(0.60, dtype=torch.float32))

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.fusion_net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fusion_net[-1].bias)

    def compute_boundary_mask(
        self,
        inpaint_mask: torch.Tensor,
        latent_size: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if inpaint_mask.dim() == 3:
            inpaint_mask = inpaint_mask.unsqueeze(1)

        mask_latent = F.interpolate(
            inpaint_mask.float(), size=latent_size, mode="bilinear", align_corners=False
        )
        mask_latent = torch.clamp(mask_latent, 0.0, 1.0)

        width_latent = max(1, int(round(self.boundary_width / 8.0)))
        kernel = width_latent * 2 + 1
        dilated = F.max_pool2d(
            mask_latent, kernel_size=kernel, stride=1, padding=width_latent
        )
        eroded = -F.max_pool2d(
            -mask_latent, kernel_size=kernel, stride=1, padding=width_latent
        )
        boundary_mask = torch.clamp(dilated - eroded, 0.0, 1.0)

        smooth = boundary_mask
        for _ in range(3):
            smooth = F.avg_pool2d(
                F.pad(smooth, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1
            )
        gradient_weight = torch.clamp(smooth * boundary_mask, 0.0, 1.0)
        return boundary_mask, gradient_weight

    def extract_boundary_features(
        self, image_latent: torch.Tensor, boundary_mask: torch.Tensor
    ) -> torch.Tensor:
        ref = next(self.boundary_encoder.parameters())
        image_latent = image_latent.to(device=ref.device, dtype=ref.dtype)
        boundary_mask = boundary_mask.to(device=ref.device, dtype=ref.dtype)
        boundary_latent = image_latent * boundary_mask
        return self.boundary_encoder(boundary_latent)

    def build_feature_pyramid(
        self,
        image_latent: torch.Tensor,
        boundary_mask: torch.Tensor,
        gradient_weight: torch.Tensor,
        target_sizes: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        base_features = self.extract_boundary_features(image_latent, boundary_mask)
        if not target_sizes:
            h, w = image_latent.shape[-2:]
            target_sizes = [
                (h, w),
                (max(1, h // 2), max(1, w // 2)),
                (max(1, h // 4), max(1, w // 4)),
                (max(1, h // 8), max(1, w // 8)),
            ]

        pyramid_features: List[torch.Tensor] = []
        pyramid_weights: List[torch.Tensor] = []
        for i, size in enumerate(target_sizes):
            feat = F.interpolate(
                base_features, size=size, mode="bilinear", align_corners=False
            )
            refine = self.context_refine[min(i, len(self.context_refine) - 1)]
            feat = feat + refine(feat)
            weight = F.interpolate(
                gradient_weight, size=size, mode="bilinear", align_corners=False
            )
            pyramid_features.append(feat)
            pyramid_weights.append(torch.clamp(weight, 0.0, 1.0))
        return pyramid_features, pyramid_weights

    def forward(
        self,
        noisy_latent: torch.Tensor,
        image_latent: torch.Tensor,
        boundary_mask: torch.Tensor,
        gradient_weight: torch.Tensor,
        fusion_strength: float = 0.5,
        noise_level: torch.Tensor = None,
    ) -> torch.Tensor:
        if noise_level is None:
            raise ValueError("Boundary fusion requires the current noise level")
        target_dtype = noisy_latent.dtype
        image_latent = image_latent.to(dtype=target_dtype, device=noisy_latent.device)
        boundary_mask = boundary_mask.to(dtype=target_dtype, device=noisy_latent.device)
        gradient_weight = gradient_weight.to(
            dtype=target_dtype, device=noisy_latent.device
        )

        boundary_features = self.extract_boundary_features(
            image_latent, boundary_mask
        ).to(dtype=target_dtype)
        attention = self.attention_net(boundary_features).to(dtype=target_dtype)
        fusion_input = torch.cat(
            [boundary_features, noisy_latent, image_latent * boundary_mask], dim=1
        )
        fusion_delta = self.fusion_net(fusion_input)

        noise_level = torch.as_tensor(
            noise_level, device=noisy_latent.device, dtype=target_dtype
        ).reshape(-1, 1, 1, 1)
        effective_weight = noise_level * float(fusion_strength) * gradient_weight
        gain = torch.sigmoid(self.residual_gain.to(dtype=target_dtype))
        fused_latent = noisy_latent + gain * effective_weight * attention * torch.tanh(fusion_delta)
        return fused_latent
