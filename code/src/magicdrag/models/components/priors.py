from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class DragRegionPrior:
    soft_region: torch.Tensor
    path_heatmap: torch.Tensor
    soft_boundary: torch.Tensor


def _blur_prior_map(
    x: torch.Tensor, kernel_size: int = 9, passes: int = 2
) -> torch.Tensor:
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    out = x
    for _ in range(max(1, passes)):
        mode = (
            "reflect"
            if out.shape[-1] > 2 * pad and out.shape[-2] > 2 * pad
            else "replicate"
        )
        out = F.avg_pool2d(
            F.pad(out, (pad, pad, pad, pad), mode=mode),
            kernel_size=kernel_size,
            stride=1,
        )
    return torch.clamp(out, 0.0, 1.0)


def _points_to_heatmap(
    points: np.ndarray, image_shape: Tuple[int, int], radius: int = 14
) -> torch.Tensor:
    h, w = image_shape
    canvas = np.zeros((h, w), dtype=np.float32)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if points.size == 0:
        return torch.zeros((1, 1, h, w), dtype=torch.float32)

    sigma = max(2.0, float(radius) / 2.0)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    for pt in points:
        x0, y0 = float(pt[0]), float(pt[1])
        x_min = max(0, int(np.floor(x0 - radius)))
        x_max = min(w, int(np.ceil(x0 + radius + 1)))
        y_min = max(0, int(np.floor(y0 - radius)))
        y_max = min(h, int(np.ceil(y0 + radius + 1)))
        if x_min >= x_max or y_min >= y_max:
            continue
        yy_patch = yy[y_min:y_max]
        xx_patch = xx[:, x_min:x_max]
        patch = np.exp(
            -((xx_patch - x0) ** 2 + (yy_patch - y0) ** 2) / (2.0 * sigma * sigma)
        ).astype(np.float32)
        canvas[y_min:y_max, x_min:x_max] = np.maximum(
            canvas[y_min:y_max, x_min:x_max], patch
        )
    return torch.from_numpy(canvas[None, None])


def _lines_to_heatmap(
    source_points: np.ndarray,
    target_points: np.ndarray,
    image_shape: Tuple[int, int],
    thickness: int = 6,
) -> torch.Tensor:
    h, w = image_shape
    canvas = np.zeros((h, w), dtype=np.float32)
    source_points = np.asarray(source_points, dtype=np.float32).reshape(-1, 2)
    target_points = np.asarray(target_points, dtype=np.float32).reshape(-1, 2)
    if source_points.size == 0 or target_points.size == 0:
        return torch.zeros((1, 1, h, w), dtype=torch.float32)

    thickness = max(1, int(thickness))
    for sp, tp in zip(source_points, target_points):
        steps = int(max(abs(float(tp[0] - sp[0])), abs(float(tp[1] - sp[1])), 1.0)) + 1
        xs = np.linspace(sp[0], tp[0], steps, dtype=np.float32)
        ys = np.linspace(sp[1], tp[1], steps, dtype=np.float32)
        for dx in range(-thickness, thickness + 1):
            for dy in range(-thickness, thickness + 1):
                if dx * dx + dy * dy > thickness * thickness:
                    continue
                xi = np.clip(np.round(xs + dx).astype(np.int32), 0, w - 1)
                yi = np.clip(np.round(ys + dy).astype(np.int32), 0, h - 1)
                canvas[yi, xi] = 1.0

    heatmap = torch.from_numpy(canvas[None, None])
    return _blur_prior_map(heatmap, kernel_size=max(5, thickness * 2 + 1), passes=2)


def compute_drag_soft_region_prior(
    source_points: np.ndarray,
    target_points: np.ndarray,
    inpaint_mask: np.ndarray,
    image_shape: Tuple[int, int],
    mask_strength: float = 0.70,
    path_strength: float = 0.20,
    endpoint_strength: float = 0.10,
) -> DragRegionPrior:
    h, w = image_shape
    mask_arr = np.asarray(inpaint_mask, dtype=np.float32)
    if mask_arr.ndim == 3:
        mask_arr = np.squeeze(mask_arr)
    mask_tensor = torch.from_numpy(mask_arr).float().unsqueeze(0).unsqueeze(0)
    if mask_tensor.shape[-2:] != (h, w):
        mask_tensor = F.interpolate(
            mask_tensor, size=(h, w), mode="bilinear", align_corners=False
        )
    if float(mask_tensor.max()) > 1.5:
        mask_tensor = mask_tensor / 255.0
    mask_tensor = torch.clamp(mask_tensor, 0.0, 1.0)

    source_points = np.asarray(source_points, dtype=np.float32).reshape(-1, 2)
    target_points = np.asarray(target_points, dtype=np.float32).reshape(-1, 2)
    if source_points.size == 0 or target_points.size == 0:
        soft_region = _blur_prior_map(mask_tensor, kernel_size=7, passes=1)
        boundary_kernel = 15
        dilated = F.max_pool2d(
            soft_region,
            kernel_size=boundary_kernel,
            stride=1,
            padding=boundary_kernel // 2,
        )
        eroded = -F.max_pool2d(
            -soft_region,
            kernel_size=boundary_kernel,
            stride=1,
            padding=boundary_kernel // 2,
        )
        soft_boundary = torch.clamp(dilated - eroded, 0.0, 1.0)
        return DragRegionPrior(
            soft_region=soft_region,
            path_heatmap=torch.zeros_like(soft_region),
            soft_boundary=soft_boundary,
        )

    avg_disp = float(
        np.linalg.norm(target_points - source_points, axis=1).mean() + 1e-6
    )
    line_radius = max(4, int(round(avg_disp * 0.12)))
    point_radius = max(8, int(round(avg_disp * 0.20)))

    path_heatmap = _lines_to_heatmap(
        source_points, target_points, (h, w), thickness=line_radius
    )
    endpoint_heatmap = _points_to_heatmap(
        np.concatenate([source_points, target_points], axis=0),
        (h, w),
        radius=point_radius,
    )

    soft_region = torch.clamp(
        mask_strength * mask_tensor
        + path_strength * path_heatmap
        + endpoint_strength * endpoint_heatmap,
        0.0,
        1.0,
    )
    soft_region = torch.maximum(soft_region, mask_tensor)
    soft_region = _blur_prior_map(
        soft_region, kernel_size=max(7, line_radius * 2 + 3), passes=2
    )

    boundary_kernel = max(5, line_radius * 2 + 3)
    if boundary_kernel % 2 == 0:
        boundary_kernel += 1
    dilated = F.max_pool2d(
        soft_region, kernel_size=boundary_kernel, stride=1, padding=boundary_kernel // 2
    )
    eroded = -F.max_pool2d(
        -soft_region,
        kernel_size=boundary_kernel,
        stride=1,
        padding=boundary_kernel // 2,
    )
    soft_boundary = torch.clamp(dilated - eroded, 0.0, 1.0)
    soft_boundary = torch.clamp(
        torch.maximum(soft_boundary, 0.5 * path_heatmap), 0.0, 1.0
    )

    return DragRegionPrior(
        soft_region=soft_region.float(),
        path_heatmap=torch.clamp(path_heatmap.float(), 0.0, 1.0),
        soft_boundary=soft_boundary.float(),
    )


def refine_mask_with_drag_prior(
    mask_latent: torch.Tensor,
    boundary_mask: torch.Tensor,
    gradient_weight: torch.Tensor,
    region_prior_latent: Optional[torch.Tensor] = None,
    path_prior_latent: Optional[torch.Tensor] = None,
    boundary_prior_latent: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    refined_mask = mask_latent
    refined_boundary = boundary_mask
    refined_weight = gradient_weight

    if region_prior_latent is not None:
        refined_mask = torch.clamp(
            torch.maximum(refined_mask, 0.60 * region_prior_latent), 0.0, 1.0
        )
    if boundary_prior_latent is not None:
        refined_boundary = torch.clamp(
            torch.maximum(refined_boundary, boundary_prior_latent), 0.0, 1.0
        )

    if path_prior_latent is None:
        path_prior_latent = 0.0
    if boundary_prior_latent is None:
        boundary_prior_latent = 0.0

    refined_weight = torch.clamp(
        0.55 * refined_weight + 0.30 * boundary_prior_latent + 0.15 * path_prior_latent,
        0.0,
        1.0,
    )
    return refined_mask, refined_boundary, refined_weight
