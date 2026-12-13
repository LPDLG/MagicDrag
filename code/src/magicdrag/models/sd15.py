from __future__ import annotations
from typing import Any, Dict, Optional
import torch
import torch.nn.functional as F

from pathlib import Path
from torch.optim import AdamW
from ..training.objective import MagicDragObjective
from .settings import ConditioningSettings, select_condition_scales
from .components import (
    DeformationConditionEncoder,
    BoundaryLatentFusion,
    UNetFeatureInjector,
    refine_mask_with_drag_prior,
)


class SD15MagicDrag(MagicDragObjective):
    def __init__(
        self,
        output_dir: str,
        ablation: str = "full",
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        use_lcm: bool = True,
        base_model_path: str = "",
        lcm_lora_path: str = "",
        taesd_path: str = "",
        local_files_only: bool = False,
    ):
        if ablation != "full":
            raise ValueError("Only the full manuscript configuration is supported by this constructor")
        from diffusers import (
            AutoPipelineForInpainting,
            AutoencoderTiny,
            LCMScheduler,
            DDPMScheduler,
        )

        self.output_dir = Path(output_dir)

        self.device = device
        self.dtype = dtype
        self.ablation = ConditioningSettings()
        self.edit_mask_rho = 0.60
        self._lpips_error: Optional[str] = None

        self.pipe = AutoPipelineForInpainting.from_pretrained(
            base_model_path,
            torch_dtype=dtype,
            safety_checker=None,
            local_files_only=local_files_only,
        ).to(device)

        if use_lcm:
            self.pipe.scheduler = LCMScheduler.from_config(
                self.pipe.scheduler.config, prediction_type="epsilon"
            )
            if lcm_lora_path:
                self.pipe.load_lora_weights(
                    lcm_lora_path,
                    weight_name="pytorch_lora_weights.safetensors",
                    local_files_only=True,
                )
                self.pipe.fuse_lora()
            if taesd_path and AutoencoderTiny is not None:
                self.pipe.vae = AutoencoderTiny.from_pretrained(
                    taesd_path,
                    torch_dtype=dtype,
                    local_files_only=local_files_only,
                ).to(device)

        self.pipe.vae.requires_grad_(False)
        self.pipe.vae.eval()
        self.pipe.unet.requires_grad_(False)
        self.pipe.unet.eval()
        if hasattr(self.pipe, "text_encoder") and self.pipe.text_encoder is not None:
            self.pipe.text_encoder.requires_grad_(False)
            self.pipe.text_encoder.eval()
        if hasattr(self.pipe.unet, "enable_gradient_checkpointing"):
            try:
                self.pipe.unet.enable_gradient_checkpointing()
            except Exception:
                pass

        self.deformation_encoder = DeformationConditionEncoder(
            in_channels=2,
            base_channels=64,
            channel_multipliers=(1, 2, 4, 4),
        ).to(device=device, dtype=dtype)
        self.boundary_fusion = BoundaryLatentFusion(
            latent_channels=4,
            boundary_width=16,
        ).to(device=device, dtype=dtype)
        self.unet_injector = UNetFeatureInjector(
            self.pipe.unet,
            cond_dim=self.deformation_encoder.context_dim,
        ).to(device=device, dtype=dtype)

        self.deformation_encoder.train()
        self.boundary_fusion.train()
        self.unet_injector.train()

        self.optimizer = AdamW(
            list(self.deformation_encoder.parameters())
            + list(self.boundary_fusion.parameters())
            + list(self.unet_injector.parameters()),
            lr=self.ablation.learning_rate,
            weight_decay=self.ablation.weight_decay,
            eps=1e-8,
        )
        self.noise_scheduler = DDPMScheduler.from_config(
            self.pipe.scheduler.config, prediction_type="epsilon"
        )
        self.initialization_checkpoint: Optional[str] = None
        self.initialization_checkpoint_sha256: Optional[str] = None
        self.initialization_checkpoint_meta: Dict[str, Any] = {}
        self.initialization_checkpoint_diagnostics: Dict[str, Any] = {}
        self.training_reference: str = "unknown"
        self.prompt_embeds = self.pipe.encode_prompt(
            "",
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )[0].to(device=device, dtype=dtype)


    def _generate_eval_images(
        self,
        batch: Dict[str, torch.Tensor],
        num_inference_steps: int,
    ) -> torch.Tensor:
        original = batch["original_image"].to(device=self.device, dtype=self.dtype)
        warped = batch["warped_image"].to(device=self.device, dtype=self.dtype)
        mask = batch["inpaint_mask"].to(device=self.device, dtype=self.dtype)

        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        mask = (mask > 0.5).to(dtype=self.dtype)
        deform, soft_region_prior, path_prior, soft_boundary_prior = (
            self._build_batch_guidance(batch, mask)
        )
        del original

        soft_region_prior = torch.clamp(soft_region_prior, 0.0, 1.0)
        path_prior = torch.clamp(path_prior, 0.0, 1.0)
        soft_boundary_prior = torch.clamp(soft_boundary_prior, 0.0, 1.0)
        edit_mask = torch.clamp(
            torch.maximum(mask, self.edit_mask_rho * soft_region_prior), 0.0, 1.0
        )

        batch_size, _, height, width = warped.shape
        latent_h, latent_w = height // 8, width // 8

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
                boundary_contexts, self.ablation.single_scale_boundary
            )
            or []
        )
        boundary_weights = (
            select_condition_scales(
                boundary_weights, self.ablation.single_scale_boundary
            )
            or []
        )

        latent = torch.randn(
            (batch_size, 4, latent_h, latent_w),
            device=self.device,
            dtype=self.dtype,
        )
        initial_noise = latent.clone()
        latent = latent * getattr(self.pipe.scheduler, "init_noise_sigma", 1.0)

        masked_warped = (warped * 2.0 - 1.0) * (1.0 - edit_mask)
        masked_warped_latent = self.encode_image(masked_warped, already_normalized=True)
        prompt_embeds_batch = self.prompt_embeds.expand(batch_size, -1, -1)

        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.pipe.scheduler.timesteps
        boundary_fusion_strength = self._effective_boundary_fusion_strength()
        preserve_strength = self._effective_preserve_strength()
        deform_guidance_scale = self._effective_deform_guidance_scale()
        boundary_hook_strength = self._effective_boundary_hook_strength()

        for step_index, timestep in enumerate(timesteps):
            conditioned_latent = latent
            if boundary_fusion_strength > 0:
                conditioned_latent = self.boundary_fusion(
                    latent,
                    boundary_image_latent,
                    boundary_mask,
                    gradient_weight,
                    fusion_strength=boundary_fusion_strength,
                    noise_level=(1.0 - self.pipe.scheduler.alphas_cumprod.to(latent)[timestep.long()]).clamp(min=0).sqrt(),
                )

            unet_input = self._prepare_unet_input(
                conditioned_latent,
                mask_latent,
                masked_warped_latent,
                timestep,
                scheduler=self.pipe.scheduler,
            )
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
                deform_strength=self._effective_deform_hook_strength(),
                boundary_strength=boundary_hook_strength,
            )
            try:
                noise_pred = self.pipe.unet(
                    unet_input,
                    timestep,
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
            latent = self.pipe.scheduler.step(
                noise_pred, timestep, latent, return_dict=False
            )[0]

            if preserve_strength > 0:
                preserve_mask = (1.0 - mask_latent).pow(2.0) * preserve_strength

                reference = warped_latent
                if step_index + 1 < len(timesteps):
                    next_t = timesteps[step_index + 1].long()
                    alpha = self.pipe.scheduler.alphas_cumprod.to(latent)[next_t]
                    reference = alpha.sqrt() * warped_latent + (1.0 - alpha).sqrt() * initial_noise
                latent = latent * (1.0 - preserve_mask) + reference * preserve_mask

        decoded = self.decode_latent_train(latent)
        pred = torch.clamp((decoded + 1.0) / 2.0, 0.0, 1.0)
        if pred.shape[-2:] != warped.shape[-2:]:
            pred = F.interpolate(
                pred, size=warped.shape[-2:], mode="bilinear", align_corners=False
            )
        pred = torch.round(pred * 255.0) / 255.0
        return pred
