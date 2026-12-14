from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ConditioningSettings:
    name: str = "full"
    use_deformation_encoder: bool = True
    use_deform_hook: bool = True
    use_deform_output_guidance: bool = True
    use_boundary_latent_fusion: bool = True
    use_boundary_hook: bool = True
    use_drag_prior: bool = True
    use_region_prior: bool = True
    use_path_prior: bool = True
    use_boundary_prior: bool = True
    use_preserve_mechanism: bool = True
    use_geometry_losses: bool = True
    use_preserve_loss: bool = True
    use_continuity_frequency_losses: bool = True
    single_scale_deform: bool = False
    single_scale_boundary: bool = False
    zero_deformation: bool = False
    shuffled_correspondence: bool = False
    random_path_prior: bool = False
    deform_guidance_scale: float = 1.0
    boundary_fusion_strength: float = 0.8
    boundary_hook_strength: float = 0.6
    soft_preserve_strength: float = 0.35
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    geometry_loss_scale: float = 1.0
    preserve_loss_scale: float = 1.0
    continuity_frequency_loss_scale: float = 1.0


def select_condition_scales(
    tensors: Optional[List[torch.Tensor]],
    use_single_scale: bool,
) -> Optional[List[torch.Tensor]]:
    if not tensors:
        return tensors
    if not use_single_scale:
        return tensors
    return [tensors[0]]


def _smooth_random_map(reference: torch.Tensor) -> torch.Tensor:
    random_map = torch.rand_like(reference)
    random_map = F.avg_pool2d(
        F.pad(random_map, (7, 7, 7, 7), mode="reflect"), kernel_size=15, stride=1
    )
    denom = random_map.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
    return random_map / denom


def apply_prior_ablation(
    binary_mask: torch.Tensor,
    region_prior: torch.Tensor,
    path_prior: torch.Tensor,
    boundary_prior: torch.Tensor,
    settings: ConditioningSettings,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not settings.use_drag_prior:
        return (
            binary_mask.clone(),
            torch.zeros_like(path_prior),
            torch.zeros_like(boundary_prior),
        )

    region = region_prior if settings.use_region_prior else binary_mask.clone()
    path = path_prior if settings.use_path_prior else torch.zeros_like(path_prior)
    boundary = (
        boundary_prior
        if settings.use_boundary_prior
        else torch.zeros_like(boundary_prior)
    )

    if settings.random_path_prior:
        support = torch.clamp(region + binary_mask, 0.0, 1.0)
        path = _smooth_random_map(path) * support
    return region, path, boundary


def apply_point_ablation(
    source_points: np.ndarray,
    target_points: np.ndarray,
    settings: ConditioningSettings,
    image_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    source = np.asarray(source_points, dtype=np.float32).reshape(-1, 2)
    target = np.asarray(target_points, dtype=np.float32).reshape(-1, 2)
    if not settings.shuffled_correspondence or len(source) == 0:
        return source, target

    if len(source) >= 2:
        perm = np.random.permutation(len(source))
        if np.all(perm == np.arange(len(source))):
            perm = np.roll(perm, 1)
        target = target[perm]
    else:
        inverted = source - (target - source)
        target = np.clip(inverted, 0.0, float(image_size - 1))
    return source, target
