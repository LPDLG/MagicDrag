from __future__ import annotations
import torch
import torch.nn.functional as F

from contextlib import contextmanager
from types import SimpleNamespace
from . import components as enhanced
from .flux import FluxFeatureInjector
from .settings import ConditioningSettings
from ..training.objective import MagicDragObjective


class NativeMagicDrag:
    def __init__(self, native, config, device="cuda:0", training=False):
        self.native = native
        self.config = config
        self.family = config["family"]
        self.device = device
        self.network = native.transformer if self.family == "flux" else native.unet
        for name in ("unet", "transformer", "vae", "text_encoder", "text_encoder_2"):
            module = getattr(native, name, None)
            if module is not None:
                module.requires_grad_(False)
                module.eval()
        self.latent_channels = int(native.vae.config.latent_channels)
        if native.vae_scale_factor != 8:
            raise ValueError("Original loss/preprocessing assumes spatial VAE factor 8")
        expected = 16 if self.family == "flux" else 4
        if self.latent_channels != expected:
            raise ValueError("Unexpected VAE channels for selected backbone")
        self.dtype = (
            torch.float32 if training else next(self.network.parameters()).dtype
        )
        self.deformation_encoder = enhanced.DeformationConditionEncoder(latent_channels=self.latent_channels).to(
            device=device, dtype=self.dtype
        )
        self.boundary_fusion = enhanced.BoundaryLatentFusion(
            latent_channels=self.latent_channels, boundary_width=16
        ).to(device=device, dtype=self.dtype)
        if self.family == "flux":
            self.unet_injector = FluxFeatureInjector(
                self.network, config["flux_injection_layers"]
            ).to(device=device, dtype=self.dtype)
        else:
            self.unet_injector = enhanced.UNetFeatureInjector(self.network, 64).to(
                device=device, dtype=self.dtype
            )
            if not self.unet_injector.adapters:
                raise ValueError("No U-Net injection targets found")
        for module in self.modules():
            module.train(training)
        self.state = None
        self.enabled = True

    def modules(self):
        return (self.deformation_encoder, self.boundary_fusion, self.unet_injector)

    def parameters(self):
        return [p for m in self.modules() for p in m.parameters()]

    def identity(self):
        import json

        def public_config(module):

            return json.loads(
                json.dumps(
                    {k: v for k, v in module.config.items() if not k.startswith("_")}
                )
            )

        return dict(
            family=self.family,
            latent_channels=self.latent_channels,
            injection_layers=self.unet_injector.module_names,
            injection_channels=[a.hidden_channels for a in self.unet_injector.adapters],
            model=self.config["model"],
            vae=public_config(self.native.vae),
            denoiser=public_config(self.network),
            scheduler=public_config(self.native.scheduler),
            source="manuscript conditioning; native scheduler/latent-width adaptations",
        )

    def pack(self, z):
        return self.native._pack_latents(
            z, z.shape[0], z.shape[1], z.shape[2], z.shape[3]
        )

    def unpack(self, z):
        return self.native._unpack_latents(
            z, self.height, self.width, self.native.vae_scale_factor
        )

    def encode(self, image, already_normalized=False, generator=None):
        if not already_normalized:
            image = image * 2 - 1
        vae = self.native.vae
        original_dtype = next(vae.parameters()).dtype

        if getattr(vae.config, "force_upcast", False):
            vae.to(dtype=torch.float32)
        try:
            with (
                torch.no_grad(),
                torch.autocast(device_type=image.device.type, enabled=False),
            ):
                latent = vae.encode(
                    image.to(dtype=next(vae.parameters()).dtype)
                ).latent_dist.sample(generator=generator)
                latent = (
                    latent - (getattr(vae.config, "shift_factor", None) or 0.0)
                ) * vae.config.scaling_factor
        finally:
            vae.to(dtype=original_dtype)
        return latent.to(dtype=self.dtype)

    def decode(self, latent):
        vae = self.native.vae
        if getattr(vae.config, "force_upcast", False):
            vae.to(dtype=torch.float32)
        with torch.autocast(device_type=latent.device.type, enabled=False):
            z = latent / vae.config.scaling_factor + (
                getattr(vae.config, "shift_factor", None) or 0.0
            )
            return vae.decode(z.to(dtype=next(vae.parameters()).dtype)).sample

    def prepare(self, image, mask, source, target, generator=None):

        self.height, self.width = image.shape[:2]
        h, w = self.height // 8, self.width // 8
        tensor = (
            torch.from_numpy(image.copy())
            .permute(2, 0, 1)[None]
            .to(self.device, self.dtype)
            / 255
        )
        raw_mask = torch.from_numpy(mask.copy())[None, None].to(self.device, self.dtype)
        field = enhanced.compute_dense_deformation_field(
            source, target, (self.height, self.width)
        )
        field = (
            torch.from_numpy(field).permute(2, 0, 1)[None].to(self.device, self.dtype)
        )
        prior = enhanced.compute_drag_soft_region_prior(
            source, target, mask, (self.height, self.width)
        )
        region = prior.soft_region.to(tensor)
        path = prior.path_heatmap.to(tensor)
        boundary = prior.soft_boundary.to(tensor)
        edit_mask = torch.maximum(raw_mask, 0.60 * region).clamp(0, 1)
        deform = self.deformation_encoder(
            F.interpolate(field, (h, w), mode="bilinear", align_corners=False)
        )
        preview = self.encode(tensor, generator=generator)
        bm, gw = self.boundary_fusion.compute_boundary_mask(edit_mask, (h, w))
        latent_mask = F.interpolate(edit_mask, (h, w), mode="nearest")
        latent_mask, bm, gw = enhanced.refine_mask_with_drag_prior(
            latent_mask,
            bm,
            gw,
            region_prior_latent=F.interpolate(
                region, (h, w), mode="bilinear", align_corners=False
            ),
            path_prior_latent=F.interpolate(
                path, (h, w), mode="bilinear", align_corners=False
            ),
            boundary_prior_latent=F.interpolate(
                boundary, (h, w), mode="bilinear", align_corners=False
            ),
        )
        latent_mask, bm, gw = (x.to(preview) for x in (latent_mask, bm, gw))
        contexts, weights = self.boundary_fusion.build_feature_pyramid(
            preview, bm, gw, [f.shape[-2:] for f in deform["context_features"]]
        )
        self.state = dict(
            preview=preview, boundary=bm, weight=gw, mask=latent_mask, deform=deform
        )
        self.unet_injector.set_active(
            deform["context_features"], contexts, weights, 1.0, 0.6
        )
        if self.family == "flux":
            self.unet_injector.grid = (h // 2, w // 2)


        return edit_mask, tensor

    def _schedule_index(self, timestep):
        schedule = self.native.scheduler
        index = getattr(schedule, "step_index", None)
        if index is not None:
            return int(index)
        return int((schedule.timesteps.to(timestep) - timestep).abs().argmin())

    def _noise_level(self, timestep, z):
        schedule = self.native.scheduler
        if hasattr(schedule, "sigmas"):
            sigma = schedule.sigmas[self._schedule_index(timestep)].to(z)
            return sigma if self.family == "flux" else sigma / (1 + sigma.square()).sqrt()
        return (1 - schedule.alphas_cumprod.to(z)[timestep.long()]).clamp(min=0).sqrt()

    def _reference_after_step(self, index, value):
        schedule = self.native.scheduler
        preview, noise = self.state["preview"].to(value), self.state["initial_noise"].to(value)
        if index + 1 >= len(schedule.timesteps):
            return preview
        if hasattr(schedule, "sigmas"):
            sigma = schedule.sigmas[index + 1].to(value)
            if self.family == "flux":
                return (1 - sigma) * preview + sigma * noise
            return preview + sigma * noise
        t = schedule.timesteps[index + 1].long()
        alpha = schedule.alphas_cumprod.to(value)[t]
        return alpha.sqrt() * preview + (1 - alpha).sqrt() * noise

    def fuse(self, z, timestep):
        s = self.state
        return self.boundary_fusion(
            z, s["preview"], s["boundary"], s["weight"], fusion_strength=0.8,
            noise_level=self._noise_level(timestep, z)
        )

    def correct(self, pred):


        return MagicDragObjective._apply_deformation_guidance(
            self, pred, self.state["deform"], scale=1.0
        )

    @contextmanager
    def sampling_hooks(self, edit_mask, image_tensor):
        native = self.native
        changes = []

        def replace(obj, name, value):
            changes.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)


        prepare_latents = native.prepare_latents

        def initial_latents(*args, **kwargs):
            result = prepare_latents(*args, **kwargs)
            if self.family == "flux":
                noise = self.unpack(result[0])
            else:
                if len(result) < 2:
                    raise RuntimeError("Native inpainting must return initial noise")
                noise = result[1]
            self.state["initial_noise"] = noise.detach().clone()
            return result

        replace(native, "prepare_latents", initial_latents)
        scheduler_step = native.scheduler.step

        def step(model_output, timestep, sample, *args, **kwargs):
            index = self._schedule_index(timestep)

            result = scheduler_step(model_output, timestep, sample, *args, **kwargs)
            value = result[0] if isinstance(result, tuple) else result.prev_sample
            spatial = self.unpack(value) if self.family == "flux" else value
            preserve = (1 - self.state["mask"]).pow(2) * 0.35
            reference = self._reference_after_step(index, spatial)
            spatial = spatial * (1 - preserve) + reference * preserve
            value = self.pack(spatial) if self.family == "flux" else spatial
            if isinstance(result, tuple):
                return (value, *result[1:])
            result.prev_sample = value
            return result

        original_forward = self.network.forward
        if self.family == "flux":

            def forward(*args, **kwargs):
                if args:
                    raise RuntimeError(
                        "Native FLUX should pass hidden_states by keyword"
                    )
                tokens = kwargs["hidden_states"]
                width = self.latent_channels * 4
                fused = self.pack(self.fuse(
                    self.unpack(tokens[..., :width]), kwargs["timestep"][0] * 1000
                ))
                kwargs["hidden_states"] = torch.cat(
                    [fused, tokens[..., width:]], dim=-1
                )
                result = original_forward(**kwargs)
                prediction = result[0] if isinstance(result, tuple) else result.sample
                prediction = self.pack(self.correct(self.unpack(prediction)))
                if isinstance(result, tuple):
                    return (prediction, *result[1:])
                result.sample = prediction
                return result
        else:
            original_scale = native.scheduler.scale_model_input

            def scale(sample, timestep):

                if sample.shape[0] not in (1, 2):
                    raise RuntimeError("Inference supports one image per prompt")
                fused = self.fuse(sample[:1], timestep)
                return original_scale(
                    fused.expand(sample.shape[0], -1, -1, -1), timestep
                )

            replace(native.scheduler, "scale_model_input", scale)

            def forward(*args, **kwargs):
                result = original_forward(*args, **kwargs)
                prediction = result[0] if isinstance(result, tuple) else result.sample
                prediction = self.correct(prediction)
                if isinstance(result, tuple):
                    return (prediction, *result[1:])
                result.sample = prediction
                return result


        original_mask = native.prepare_mask_latents

        def mask_latents(*args, **kwargs):
            import inspect

            bound = inspect.signature(original_mask).bind(*args, **kwargs)
            bound.arguments["mask"] = edit_mask
            if "masked_image" in bound.arguments:
                bound.arguments["masked_image"] = (image_tensor * 2 - 1) * (
                    1 - edit_mask
                )
            result = original_mask(*bound.args, **bound.kwargs)

            if self.family != "flux":
                mask, masked = result
                mask = self.state["mask"].to(mask).expand(mask.shape[0], -1, -1, -1)
                return mask, masked
            return result

        replace(native, "prepare_mask_latents", mask_latents)
        replace(self.network, "forward", forward)
        replace(native.scheduler, "step", step)
        try:
            yield
        finally:
            for obj, name, old in reversed(changes):
                setattr(obj, name, old)
            self.unet_injector.clear_active()
            self.state = None

    def generate(self, image, mask, source, target, seed):
        from PIL import Image

        kwargs = dict(
            prompt="",
            image=Image.fromarray(image),
            mask_image=Image.fromarray((mask * 255).astype("uint8")),
            height=image.shape[0],
            width=image.shape[1],
            num_inference_steps=self.config["steps"],
            guidance_scale=self.config["guidance"],
            generator=torch.Generator(device=self.device).manual_seed(seed),
        )
        if self.family == "flux":
            kwargs["max_sequence_length"] = 512
        else:
            kwargs["strength"] = self.config["strength"]
        if not self.enabled:
            return self.native(**kwargs).images[0]


        edit_mask, tensor = self.prepare(
            image,
            mask,
            source,
            target,
            generator=torch.Generator(device=self.device).manual_seed(seed),
        )
        with self.sampling_hooks(edit_mask, tensor):
            result = self.native(**kwargs).images[0]
        return result


class FlowTrainingSchedule:


    config = SimpleNamespace(num_train_timesteps=1000)

    @staticmethod
    def sigma(t):
        return ((t.float() + 1) / 1000).view(-1, 1, 1, 1)

    def add_noise(self, target, noise, t):
        s = self.sigma(t).to(target)
        return (1 - s) * target + s * noise


class NativeTrainingObjective(MagicDragObjective):


    def __init__(self, core):
        self.core = core
        self.native = core.native
        self.device = core.device
        self.dtype = core.dtype
        self.ablation = ConditioningSettings()
        self.edit_mask_rho = 0.60
        for name in ("deformation_encoder", "boundary_fusion", "unet_injector"):
            setattr(self, name, getattr(core, name))
        from diffusers import DDPMScheduler

        self.noise_scheduler = (
            FlowTrainingSchedule()
            if core.family == "flux"
            else DDPMScheduler.from_config(self.native.scheduler.config)
        )
        self.pipe = SimpleNamespace(
            unet=self.predict, vae=self.native.vae, scheduler=self.native.scheduler
        )
        with torch.no_grad():
            if core.family == "flux":
                self.text, self.pooled, self.text_ids = self.native.encode_prompt(
                    "", device=self.device, max_sequence_length=512
                )
            elif core.family == "sdxl":
                self.text, _, self.pooled, _ = self.native.encode_prompt(
                    "",
                    device=self.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )
            else:
                self.text = self.native.encode_prompt(
                    "",
                    device=self.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )[0]
        self.prompt_embeds = self.text

    def encode_image(self, image, already_normalized=False):
        return self.core.encode(image, already_normalized)

    def decode_latent_train(self, z):
        return self.core.decode(z)

    def _build_batch_guidance(self, batch, mask):
        result = super()._build_batch_guidance(batch, mask)
        self.full_edit_mask = torch.maximum(mask, 0.60 * result[1]).clamp(0, 1)
        self.core.height, self.core.width = mask.shape[-2:]
        return result

    def _prepare_unet_input(
        self, latent, mask_latent, masked_image_latent, timesteps, scheduler=None
    ):
        if self.core.family != "flux":
            return torch.cat([latent, mask_latent, masked_image_latent], dim=1)
        b, c, h, w = latent.shape
        self.unet_injector.grid = (h // 2, w // 2)

        mask = (
            self.full_edit_mask[:, 0]
            .reshape(b, h, 8, w, 8)
            .permute(0, 2, 4, 1, 3)
            .reshape(b, 64, h, w)
        )
        return torch.cat(
            [
                self.core.pack(latent),
                self.core.pack(masked_image_latent),
                self.core.pack(mask),
            ],
            dim=-1,
        )

    def predict(self, inputs, timesteps, encoder_hidden_states, return_dict=False):
        native = self.native
        b = inputs.shape[0]
        core = self.core
        dtype = next(core.network.parameters()).dtype
        kwargs = dict(
            encoder_hidden_states=encoder_hidden_states.to(dtype), return_dict=False
        )
        if core.family == "sdxl":

            if getattr(native.config, "requires_aesthetics_score", False):
                raise ValueError(
                    "This adapter targets the selected standard SDXL inpainting checkpoint"
                )
            ids = torch.tensor(
                [[core.height, core.width, 0, 0, core.height, core.width]],
                device=self.device,
                dtype=dtype,
            ).expand(b, -1)
            kwargs["added_cond_kwargs"] = dict(
                text_embeds=self.pooled.to(dtype).expand(b, -1), time_ids=ids
            )
        if core.family == "flux":
            sigma = self.noise_scheduler.sigma(timesteps).flatten().to(dtype)
            guidance = (
                torch.full(
                    (b,), core.config["guidance"], device=self.device, dtype=dtype
                )
                if native.transformer.config.guidance_embeds
                else None
            )
            ids = native._prepare_latent_image_ids(
                b, core.height // 16, core.width // 16, self.device, dtype
            )
            value = native.transformer(
                hidden_states=inputs.to(dtype),
                timestep=sigma,
                guidance=guidance,
                pooled_projections=self.pooled.to(dtype).expand(b, -1),
                img_ids=ids,
                txt_ids=self.text_ids,
                **kwargs,
            )[0]
            return (core.unpack(value).float(),)
        return native.unet(inputs.to(dtype), timesteps, **kwargs)

    def _coefficients(self, t, x):
        a = (
            self.noise_scheduler.alphas_cumprod.to(x)[t]
            .view(-1, 1, 1, 1)
            .clamp(min=1e-6)
        )
        return a.sqrt(), (1 - a).sqrt()

    def _boundary_noise_level(self, timesteps, latent):
        if self.core.family == "flux":
            return self.noise_scheduler.sigma(timesteps).to(latent)
        return super()._boundary_noise_level(timesteps, latent)

    def _training_prediction_target(self, noise, target, timesteps):
        if self.core.family == "flux":
            return noise - target
        kind = self.noise_scheduler.config.prediction_type
        if kind == "epsilon":
            return noise
        if kind == "sample":
            return target
        if kind == "v_prediction":
            a, sigma = self._coefficients(timesteps, target)
            return a * noise - sigma * target
        raise ValueError(kind)

    def _compute_epsilon_target(self, current, target, t):
        if self.core.family == "flux":
            return (current - target) / self.noise_scheduler.sigma(t).to(current)
        a, s = self._coefficients(t, current)
        eps = (current - a * target) / s.clamp(min=1e-6)
        kind = self.noise_scheduler.config.prediction_type
        if kind == "epsilon":
            return eps
        if kind == "v_prediction":
            return a * eps - s * target
        if kind == "sample":
            return target
        raise ValueError(f"Unsupported prediction target {kind}")

    def _predict_x0(self, current, pred, t):
        if self.core.family == "flux":
            return current - self.noise_scheduler.sigma(t).to(current) * pred
        a, s = self._coefficients(t, current)
        kind = self.noise_scheduler.config.prediction_type
        if kind == "epsilon":
            return (current - s * pred) / a
        if kind == "v_prediction":
            return a * current - s * pred
        if kind == "sample":
            return pred
        raise ValueError(kind)
