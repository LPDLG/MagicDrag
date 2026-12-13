from __future__ import annotations
from typing import Dict, Tuple
import torch
import torch.nn.functional as F


class RegionMetrics:
    @staticmethod
    def _gaussian_blur_11(image: torch.Tensor) -> torch.Tensor:
        coords = torch.arange(11, device=image.device, dtype=image.dtype) - 5
        kernel_1d = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        kernel = kernel_2d.view(1, 1, 11, 11).expand(image.shape[1], 1, 11, 11)
        padded = F.pad(image, (5, 5, 5, 5), mode="reflect")
        return F.conv2d(padded, kernel, groups=image.shape[1])

    @staticmethod
    def _ssim_map(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        c1 = 0.01**2
        c2 = 0.03**2
        mu_x = RegionMetrics._gaussian_blur_11(pred)
        mu_y = RegionMetrics._gaussian_blur_11(target)
        sigma_x = RegionMetrics._gaussian_blur_11(pred * pred) - mu_x * mu_x
        sigma_y = RegionMetrics._gaussian_blur_11(target * target) - mu_y * mu_y
        sigma_xy = RegionMetrics._gaussian_blur_11(pred * target) - mu_x * mu_y
        value = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
        )
        return value.clamp(-1.0, 1.0)

    @staticmethod
    def _ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            RegionMetrics._ssim_map(pred, target).mean(dim=(1, 2, 3)).clamp(-1.0, 1.0)
        )

    @staticmethod
    def _resize_eval_weight(
        weight: torch.Tensor, size: Tuple[int, int], mode: str = "bilinear"
    ) -> torch.Tensor:
        if weight.dim() == 3:
            weight = weight.unsqueeze(1)
        weight = weight.float()
        if weight.shape[-2:] == size:
            return weight
        if mode == "nearest":
            return F.interpolate(weight, size=size, mode="nearest")
        return F.interpolate(weight, size=size, mode=mode, align_corners=False)

    @staticmethod
    def _masked_channel_mean(
        values: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        if weight.dim() == 3:
            weight = weight.unsqueeze(1)
        weight = weight.to(device=values.device, dtype=values.dtype)
        if weight.shape[-2:] != values.shape[-2:]:
            weight = F.interpolate(
                weight, size=values.shape[-2:], mode="bilinear", align_corners=False
            )
        if weight.shape[1] == 1 and values.shape[1] != 1:
            weight = weight.expand(-1, values.shape[1], -1, -1)
        denom = weight.sum(dim=(1, 2, 3)).clamp(min=1e-6)
        return (values * weight).sum(dim=(1, 2, 3)) / denom

    @staticmethod
    def _morphological_boundary(
        mask: torch.Tensor, kernel_size: int = 15
    ) -> torch.Tensor:
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        padding = kernel_size // 2
        dilated = F.max_pool2d(
            mask.float(), kernel_size=kernel_size, stride=1, padding=padding
        )
        eroded = -F.max_pool2d(
            -mask.float(), kernel_size=kernel_size, stride=1, padding=padding
        )
        return torch.clamp(dilated - eroded, 0.0, 1.0)

    def _masked_ssim(
        self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return self._masked_channel_mean(self._ssim_map(pred, target), weight).clamp(
            -1.0, 1.0
        )

    def _masked_gradient_l1_values(
        self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        pred_dx, pred_dy = self._gradient_map(pred)
        target_dx, target_dy = self._gradient_map(target)
        dx = self._masked_channel_mean((pred_dx - target_dx).abs(), weight)
        dy = self._masked_channel_mean((pred_dy - target_dy).abs(), weight)
        return 0.5 * (dx + dy)

    def _build_eval_metric_weights(
        self,
        batch: Dict[str, torch.Tensor],
        target_size: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        mask = batch["inpaint_mask"].to(device=self.device, dtype=torch.float32)
        mask = self._resize_eval_weight(mask, target_size, mode="nearest")
        mask = (mask > 0.5).float()

        soft_region = batch["soft_region_prior"].to(
            device=self.device, dtype=torch.float32
        )
        path_prior = batch["path_prior"].to(device=self.device, dtype=torch.float32)
        soft_boundary = batch["soft_boundary_prior"].to(
            device=self.device, dtype=torch.float32
        )
        soft_region = torch.clamp(
            self._resize_eval_weight(soft_region, target_size), 0.0, 1.0
        )
        path_prior = torch.clamp(
            self._resize_eval_weight(path_prior, target_size), 0.0, 1.0
        )
        soft_boundary = torch.clamp(
            self._resize_eval_weight(soft_boundary, target_size), 0.0, 1.0
        )


        edit = soft_region
        boundary = soft_boundary
        outside = torch.clamp(1.0 - edit, 0.0, 1.0)
        return {
            "edit": edit,
            "boundary": boundary,
            "path": path_prior,
            "outside": outside,
        }

    @staticmethod
    def _prepare_lpips_input(image: torch.Tensor) -> torch.Tensor:
        image = image.float().clamp(0.0, 1.0)
        if image.shape[-2:] != (224, 224):
            image = F.interpolate(
                image, size=(224, 224), mode="bilinear", align_corners=False
            )
        return image * 2.0 - 1.0

    def _gradient_map(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dx = x[:, :, :, 1:] - x[:, :, :, :-1]
        dy = x[:, :, 1:, :] - x[:, :, :-1, :]
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        return dx, dy
