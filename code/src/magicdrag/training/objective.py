from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from ..models.settings import (
    apply_point_ablation,
    apply_prior_ablation,
    select_condition_scales,
)
from ..models.components import (
    compute_dense_deformation_field,
    compute_drag_soft_region_prior,
    refine_mask_with_drag_prior,
)


class MagicDragObjective:
    def _effective_deform_guidance_scale(self) -> float:
        if (
            not self.ablation.use_deformation_encoder
            or not self.ablation.use_deform_output_guidance
        ):
            return 0.0
        return float(self.ablation.deform_guidance_scale)

    def _effective_boundary_fusion_strength(self) -> float:
        if not self.ablation.use_boundary_latent_fusion:
            return 0.0
        return float(self.ablation.boundary_fusion_strength)

    def _effective_boundary_hook_strength(self) -> float:
        if not self.ablation.use_boundary_hook:
            return 0.0
        return float(self.ablation.boundary_hook_strength)

    def _effective_preserve_strength(self) -> float:
        if not self.ablation.use_preserve_mechanism:
            return 0.0
        return float(self.ablation.soft_preserve_strength)

    def _align_boundary_inputs(
        self,
        image_latent: torch.Tensor,
        boundary_mask: torch.Tensor,
        gradient_weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        reference = next(self.boundary_fusion.parameters())
        kwargs = {"device": reference.device, "dtype": reference.dtype}
        return (
            image_latent.to(**kwargs),
            boundary_mask.to(**kwargs),
            gradient_weight.to(**kwargs),
        )

    def set_inference_dtype(self, dtype: torch.dtype) -> None:
        self.pipe = self.pipe.to(device=self.device, dtype=dtype)
        self.deformation_encoder = self.deformation_encoder.to(
            device=self.device, dtype=dtype
        )
        self.boundary_fusion = self.boundary_fusion.to(device=self.device, dtype=dtype)
        self.unet_injector = self.unet_injector.to(device=self.device, dtype=dtype)
        self.prompt_embeds = self.prompt_embeds.to(device=self.device, dtype=dtype)
        self.dtype = dtype
        print(f"Evaluation dtype: {dtype}")

    def _build_batch_guidance(
        self,
        batch: Dict[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _, height, width = mask.shape
        handle_points = batch["handle_points"].cpu().numpy()
        target_points = batch["target_points"].cpu().numpy()
        point_counts = batch["point_count"].cpu().numpy()

        deform_list: List[torch.Tensor] = []
        region_list: List[torch.Tensor] = []
        path_list: List[torch.Tensor] = []
        boundary_list: List[torch.Tensor] = []

        for idx in range(batch_size):
            num_points = int(point_counts[idx])
            sample_mask = mask[idx : idx + 1]
            if num_points <= 0:
                deform_tensor = torch.zeros(
                    (1, 2, height, width), device=self.device, dtype=self.dtype
                )
                region_prior = sample_mask.clone()
                path_prior = torch.zeros_like(sample_mask)
                boundary_prior = torch.zeros_like(sample_mask)
            else:
                source = handle_points[idx, :num_points]
                target = target_points[idx, :num_points]
                prior_source, prior_target = source, target
                deform_source, deform_target = apply_point_ablation(
                    source,
                    target,
                    self.ablation,
                    image_size=height,
                )
                deform_arr = compute_dense_deformation_field(
                    deform_source, deform_target, (height, width)
                )
                if (
                    self.ablation.zero_deformation
                    or not self.ablation.use_deformation_encoder
                ):
                    deform_arr = np.zeros_like(deform_arr)
                deform_tensor = (
                    torch.from_numpy(deform_arr)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=self.device, dtype=self.dtype)
                )
                drag_prior = compute_drag_soft_region_prior(
                    prior_source,
                    prior_target,
                    sample_mask[0, 0].detach().cpu().numpy(),
                    (height, width),
                )
                region_prior = drag_prior.soft_region.to(
                    device=self.device, dtype=self.dtype
                )
                path_prior = drag_prior.path_heatmap.to(
                    device=self.device, dtype=self.dtype
                )
                boundary_prior = drag_prior.soft_boundary.to(
                    device=self.device, dtype=self.dtype
                )
                region_prior, path_prior, boundary_prior = apply_prior_ablation(
                    sample_mask,
                    region_prior,
                    path_prior,
                    boundary_prior,
                    self.ablation,
                )

            deform_list.append(deform_tensor)
            region_list.append(region_prior)
            path_list.append(path_prior)
            boundary_list.append(boundary_prior)

        return (
            torch.cat(deform_list, dim=0),
            torch.cat(region_list, dim=0),
            torch.cat(path_list, dim=0),
            torch.cat(boundary_list, dim=0),
        )

    def encode_image(
        self, image: torch.Tensor, already_normalized: bool = False
    ) -> torch.Tensor:
        if not already_normalized:
            image = image * 2.0 - 1.0
        scaling_factor = getattr(self.pipe.vae.config, "scaling_factor", 0.18215)
        encoded = self.pipe.vae.encode(image)
        if hasattr(encoded, "latent_dist"):
            latent = encoded.latent_dist.sample()
        elif hasattr(encoded, "latents"):
            latent = encoded.latents
        else:
            latent = encoded[0] if isinstance(encoded, tuple) else encoded
        return latent * scaling_factor

    def decode_latent_train(self, latent: torch.Tensor) -> torch.Tensor:
        scaling_factor = getattr(self.pipe.vae.config, "scaling_factor", 0.18215)
        decoded = self.pipe.vae.decode(latent / scaling_factor)
        if hasattr(decoded, "sample"):
            return decoded.sample
        return decoded[0] if isinstance(decoded, tuple) else decoded

    def _prepare_unet_input(
        self,
        latent: torch.Tensor,
        mask_latent: torch.Tensor,
        masked_image_latent: torch.Tensor,
        timesteps: torch.Tensor,
        scheduler: Optional[Any] = None,
    ) -> torch.Tensor:
        active_scheduler = scheduler if scheduler is not None else self.noise_scheduler
        latent_model_input = active_scheduler.scale_model_input(latent, timesteps)
        in_channels = int(
            getattr(self.pipe.unet.config, "in_channels", latent_model_input.shape[1])
        )
        if in_channels == 9:
            return torch.cat(
                [latent_model_input, mask_latent, masked_image_latent], dim=1
            )
        if in_channels == latent_model_input.shape[1]:
            return latent_model_input
        if in_channels > latent_model_input.shape[1]:
            return torch.cat(
                [latent_model_input, mask_latent, masked_image_latent], dim=1
            )
        return latent_model_input

    def _apply_deformation_guidance(
        self,
        noise_pred: torch.Tensor,
        deform_condition: Dict[str, List[torch.Tensor]],
        scale: float,
    ) -> torch.Tensor:
        if scale <= 0:
            return noise_pred
        best_index = 0
        best_score = None
        for i, feature in enumerate(deform_condition["scales"]):
            fh, fw = feature.shape[-2:]
            th, tw = noise_pred.shape[-2:]
            score = abs(np.log((th + 1e-6) / (fh + 1e-6))) + abs(
                np.log((tw + 1e-6) / (fw + 1e-6))
            )
            if best_score is None or score < best_score:
                best_score = score
                best_index = i

        scale_map = deform_condition["scales"][best_index]
        shift_map = deform_condition["shifts"][best_index]
        scale_map = F.interpolate(
            scale_map, size=noise_pred.shape[-2:], mode="bilinear", align_corners=False
        )
        shift_map = F.interpolate(
            shift_map, size=noise_pred.shape[-2:], mode="bilinear", align_corners=False
        )

        if scale_map.shape[1] < noise_pred.shape[1]:
            pad = noise_pred.shape[1] - scale_map.shape[1]
            scale_map = F.pad(scale_map, (0, 0, 0, 0, 0, pad))
            shift_map = F.pad(shift_map, (0, 0, 0, 0, 0, pad))
        elif scale_map.shape[1] > noise_pred.shape[1]:
            scale_map = scale_map[:, : noise_pred.shape[1]]
            shift_map = shift_map[:, : noise_pred.shape[1]]

        scale_map = torch.tanh(scale_map)
        shift_map = torch.tanh(shift_map)
        gate = torch.sigmoid(torch.mean(torch.abs(scale_map), dim=(2, 3), keepdim=True))
        return (
            noise_pred * (1.0 + 0.50 * float(scale) * gate * scale_map)
            + 0.50 * float(scale) * shift_map
        )

    def _predict_x0(
        self,
        current_latent: torch.Tensor,
        noise_pred: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(
            device=current_latent.device,
            dtype=current_latent.dtype,
        )
        alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1).clamp(min=1e-6)
        sqrt_alpha = torch.sqrt(alpha_t)
        sqrt_one_minus = torch.sqrt(1.0 - alpha_t)
        return (current_latent - sqrt_one_minus * noise_pred) / sqrt_alpha

    def _compute_epsilon_target(
        self,
        current_latent: torch.Tensor,
        target_latent: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(
            device=current_latent.device,
            dtype=current_latent.dtype,
        )
        alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1).clamp(min=1e-6)
        sqrt_alpha = torch.sqrt(alpha_t)
        sqrt_one_minus = torch.sqrt(1.0 - alpha_t)
        return (current_latent - sqrt_alpha * target_latent) / sqrt_one_minus.clamp(
            min=1e-6
        )

    def _masked_smooth_l1(
        self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        if weight.dim() == 3:
            weight = weight.unsqueeze(1)
        weight = weight.to(dtype=pred.dtype, device=pred.device)
        loss = F.smooth_l1_loss(pred, target, reduction="none")
        weighted = loss * weight
        denom = weight.sum() * pred.shape[1] + 1e-6
        return weighted.sum() / denom

    def _gradient_map(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dx = x[:, :, :, 1:] - x[:, :, :, :-1]
        dy = x[:, :, 1:, :] - x[:, :, :-1, :]
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        return dx, dy

    def _masked_gradient_loss(
        self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        if weight.dim() == 3:
            weight = weight.unsqueeze(1)
        pred_dx, pred_dy = self._gradient_map(pred)
        target_dx, target_dy = self._gradient_map(target)
        loss_x = self._masked_smooth_l1(pred_dx, target_dx, weight)
        loss_y = self._masked_smooth_l1(pred_dy, target_dy, weight)
        return 0.5 * (loss_x + loss_y)

    def _laplacian_response(self, x: torch.Tensor) -> torch.Tensor:
        kernel = torch.tensor(
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
            device=x.device,
            dtype=x.dtype,
        ).view(1, 1, 3, 3)
        kernel = kernel.repeat(x.shape[1], 1, 1, 1)
        return F.conv2d(x, kernel, padding=1, groups=x.shape[1])

    def _masked_multiscale_frequency_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
        levels: int = 3,
    ) -> torch.Tensor:
        if weight.dim() == 3:
            weight = weight.unsqueeze(1)
        weight = weight.to(dtype=pred.dtype, device=pred.device)
        weight = F.interpolate(
            weight, size=pred.shape[-2:], mode="bilinear", align_corners=False
        )

        total = pred.new_tensor(0.0)
        valid_levels = 0
        cur_pred = pred
        cur_target = target
        cur_weight = weight
        for _ in range(levels):
            pred_lap = self._laplacian_response(cur_pred)
            target_lap = self._laplacian_response(cur_target)
            total = total + self._masked_smooth_l1(pred_lap, target_lap, cur_weight)
            valid_levels += 1
            if min(cur_pred.shape[-2:]) <= 32:
                break
            cur_pred = F.avg_pool2d(cur_pred, kernel_size=2, stride=2)
            cur_target = F.avg_pool2d(cur_target, kernel_size=2, stride=2)
            cur_weight = F.avg_pool2d(cur_weight, kernel_size=2, stride=2)

        return total / max(1, valid_levels)

    def compute_loss(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        original = batch["original_image"].to(device=self.device, dtype=self.dtype)
        reference = batch.get("reference_image", batch["original_image"]).to(
            device=self.device,
            dtype=self.dtype,
        )
        warped = batch["warped_image"].to(device=self.device, dtype=self.dtype)
        mask = batch["inpaint_mask"].to(device=self.device, dtype=self.dtype)

        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        mask = (mask > 0.5).to(dtype=self.dtype)
        deform, soft_region_prior, path_prior, soft_boundary_prior = (
            self._build_batch_guidance(batch, mask)
        )
        soft_region_prior = torch.clamp(soft_region_prior, 0.0, 1.0)
        path_prior = torch.clamp(path_prior, 0.0, 1.0)
        soft_boundary_prior = torch.clamp(soft_boundary_prior, 0.0, 1.0)

        edit_mask = torch.clamp(
            torch.maximum(mask, self.edit_mask_rho * soft_region_prior), 0.0, 1.0
        )
        batch_size, _, height, width = original.shape
        latent_h, latent_w = height // 8, width // 8

        original_latent = self.encode_image(original)
        reference_latent = self.encode_image(reference)
        warped_latent = self.encode_image(warped)
        mask_latent = F.interpolate(
            edit_mask, size=(latent_h, latent_w), mode="nearest"
        )
        deform_latent = F.interpolate(
            deform, size=(latent_h, latent_w), mode="bilinear", align_corners=False
        )
        region_prior_latent = F.interpolate(
            soft_region_prior,
            size=(latent_h, latent_w),
            mode="bilinear",
            align_corners=False,
        )
        path_prior_latent = F.interpolate(
            path_prior, size=(latent_h, latent_w), mode="bilinear", align_corners=False
        )
        boundary_prior_latent = F.interpolate(
            soft_boundary_prior,
            size=(latent_h, latent_w),
            mode="bilinear",
            align_corners=False,
        )

        
        
        target_latent = reference_latent

        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=self.device,
        ).long()
        noise = torch.randn_like(target_latent)
        noisy_latent = self.noise_scheduler.add_noise(target_latent, noise, timesteps)

        deform_condition = None
        if self.ablation.use_deformation_encoder:
            deform_condition = self.deformation_encoder(
                deform_latent, target_sizes=None
            )
            deform_condition["context_features"] = (
                select_condition_scales(
                    deform_condition["context_features"],
                    self.ablation.single_scale_deform,
                )
                or []
            )
            deform_condition["scales"] = (
                select_condition_scales(
                    deform_condition["scales"],
                    self.ablation.single_scale_deform,
                )
                or []
            )
            deform_condition["shifts"] = (
                select_condition_scales(
                    deform_condition["shifts"],
                    self.ablation.single_scale_deform,
                )
                or []
            )

        boundary_mask, gradient_weight = self.boundary_fusion.compute_boundary_mask(
            edit_mask, (latent_h, latent_w)
        )
        if self.ablation.use_drag_prior:
            mask_latent, boundary_mask, gradient_weight = refine_mask_with_drag_prior(
                mask_latent,
                boundary_mask,
                gradient_weight,
                region_prior_latent=region_prior_latent,
                path_prior_latent=path_prior_latent,
                boundary_prior_latent=boundary_prior_latent,
            )
        mask_latent = mask_latent.to(device=self.device, dtype=self.dtype)
        boundary_image_latent, boundary_mask, gradient_weight = (
            self._align_boundary_inputs(
                warped_latent,
                boundary_mask,
                gradient_weight,
            )
        )

        if deform_condition is not None and deform_condition["context_features"]:
            target_sizes = [
                feat.shape[-2:] for feat in deform_condition["context_features"]
            ]
        else:
            target_sizes = [
                (latent_h, latent_w),
                (max(1, latent_h // 2), max(1, latent_w // 2)),
                (max(1, latent_h // 4), max(1, latent_w // 4)),
                (max(1, latent_h // 8), max(1, latent_w // 8)),
            ]
        boundary_contexts, boundary_weights = (
            self.boundary_fusion.build_feature_pyramid(
                boundary_image_latent,
                boundary_mask,
                gradient_weight,
                target_sizes,
            )
        )
        boundary_contexts = (
            select_condition_scales(
                boundary_contexts,
                self.ablation.single_scale_boundary,
            )
            or []
        )
        boundary_weights = (
            select_condition_scales(
                boundary_weights,
                self.ablation.single_scale_boundary,
            )
            or []
        )

        current_latent = noisy_latent
        boundary_fusion_strength = self._effective_boundary_fusion_strength()
        if boundary_fusion_strength > 0:
            current_latent = self.boundary_fusion(
                current_latent,
                boundary_image_latent,
                boundary_mask,
                gradient_weight,
                fusion_strength=boundary_fusion_strength,
            )

        preserve_strength = self._effective_preserve_strength()
        if preserve_strength > 0:
            preserve_mask = (1.0 - mask_latent).pow(2.0) * preserve_strength
            current_latent = (
                current_latent * (1.0 - preserve_mask) + warped_latent * preserve_mask
            )

        masked_warped = (warped * 2.0 - 1.0) * (1.0 - edit_mask)
        masked_warped_latent = self.encode_image(masked_warped, already_normalized=True)
        unet_input = self._prepare_unet_input(
            current_latent, mask_latent, masked_warped_latent, timesteps
        )
        prompt_embeds_batch = self.prompt_embeds.expand(batch_size, -1, -1)

        deform_guidance_scale = self._effective_deform_guidance_scale()
        boundary_hook_strength = self._effective_boundary_hook_strength()
        self.unet_injector.set_active(
            deform_contexts=None
            if (deform_condition is None or not self.ablation.use_deform_hook)
            else deform_condition["context_features"],
            boundary_contexts=boundary_contexts
            if self.ablation.use_boundary_hook
            else None,
            boundary_weights=boundary_weights
            if self.ablation.use_boundary_hook
            else None,
            deform_strength=deform_guidance_scale
            if self.ablation.use_deform_hook
            else 0.0,
            boundary_strength=boundary_hook_strength,
        )
        try:
            noise_pred = self.pipe.unet(
                unet_input,
                timesteps,
                encoder_hidden_states=prompt_embeds_batch,
                return_dict=False,
            )[0]
        finally:
            self.unet_injector.clear_active()

        if deform_condition is not None and deform_guidance_scale > 0:
            noise_pred = self._apply_deformation_guidance(
                noise_pred,
                deform_condition,
                scale=deform_guidance_scale,
            )

        epsilon_target = self._compute_epsilon_target(
            current_latent, target_latent, timesteps
        )
        pred_x0 = self._predict_x0(current_latent, noise_pred, timesteps)

        losses: Dict[str, torch.Tensor] = {}
        losses["noise"] = F.smooth_l1_loss(noise_pred, epsilon_target)
        losses["masked_recon"] = self._masked_smooth_l1(
            pred_x0, target_latent, mask_latent
        )
        losses["boundary"] = self._masked_smooth_l1(
            pred_x0, target_latent, boundary_mask
        )

        deform_mag = torch.norm(deform_latent, dim=1, keepdim=True)
        deform_mag = deform_mag / deform_mag.amax(dim=(1, 2, 3), keepdim=True).clamp(
            min=1e-6
        )
        deform_focus = torch.clamp(
            mask_latent + 0.35 * deform_mag + 0.25 * path_prior_latent, 0.0, 1.0
        )
        losses["deform"] = self._masked_smooth_l1(pred_x0, target_latent, deform_focus)
        losses["path"] = self._masked_smooth_l1(
            pred_x0, target_latent, path_prior_latent
        )
        losses["preserve"] = self._masked_smooth_l1(
            pred_x0, original_latent, 1.0 - mask_latent
        )

        continuity_weight = torch.clamp(
            boundary_mask + 0.35 * boundary_prior_latent, 0.0, 1.0
        )
        losses["continuity"] = self._masked_gradient_loss(
            pred_x0, target_latent, continuity_weight
        )

        pred_image = self.decode_latent_train(pred_x0)
        with torch.no_grad():
            target_image = self.decode_latent_train(target_latent)
        pred_image_small = F.interpolate(
            pred_image, scale_factor=0.5, mode="bilinear", align_corners=False
        )
        target_image_small = F.interpolate(
            target_image,
            size=pred_image_small.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        brush_weight = torch.clamp(
            0.55 * path_prior + 0.45 * soft_boundary_prior, 0.0, 1.0
        )
        brush_weight_small = F.interpolate(
            brush_weight,
            size=pred_image_small.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        losses["brush_freq"] = self._masked_multiscale_frequency_loss(
            pred_image_small,
            target_image_small,
            brush_weight_small,
            levels=3,
        )
        losses["ink"] = self._masked_gradient_loss(
            pred_image_small, target_image_small, brush_weight_small
        )

        total_loss = losses["noise"] + 0.30 * losses["masked_recon"]
        if self.ablation.use_geometry_losses:
            geometry_loss = (
                0.20 * losses["boundary"]
                + 0.15 * losses["deform"]
                + 0.08 * losses["path"]
            )
            total_loss = total_loss + self.ablation.geometry_loss_scale * geometry_loss
        if self.ablation.use_preserve_loss:
            total_loss = (
                total_loss
                + self.ablation.preserve_loss_scale * 0.10 * losses["preserve"]
            )
        if self.ablation.use_continuity_frequency_losses:
            continuity_frequency_loss = (
                0.10 * losses["continuity"]
                + 0.06 * losses["brush_freq"]
                + 0.05 * losses["ink"]
            )
            total_loss = (
                total_loss
                + self.ablation.continuity_frequency_loss_scale
                * continuity_frequency_loss
            )

        scalar_losses = {
            key: float(value.detach().item()) for key, value in losses.items()
        }
        scalar_losses["total"] = float(total_loss.detach().item())
        return total_loss, scalar_losses
