

import torch
from .checkpoints import MODULE_NAMES, load_modules
from ..runtime.precision import configure_fp32


def native_config(cfg):
    return dict(
        family=cfg["family"],
        model=cfg["paths"]["model"],
        steps=cfg["steps"],
        image_size=cfg["image_size"],
        guidance=cfg["guidance"],
        strength=cfg["strength"],
        flux_injection_layers=cfg.get("flux_injection_layers", []),
    )


def create_model(cfg, device, training=False, checkpoint=None, expected_sha256=None):
    configure_fp32()
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. No GPU run has been started.")
    if cfg["backbone"] == "sd15":
        from .sd15 import SD15MagicDrag

        model = SD15MagicDrag(
            output_dir=".",
            device=device,
            dtype=getattr(torch, cfg["training"].get("dtype", "float32") if training else cfg["inference_dtype"]),
            use_lcm=True,
            base_model_path=cfg["paths"]["model"],
            lcm_lora_path=cfg["paths"]["lcm_lora"],
            taesd_path=cfg["paths"]["taesd"],
            local_files_only=True,
        )
        model.edit_mask_rho = 0.60
        model.pipe.set_progress_bar_config(disable=True)

        if not training and hasattr(model.pipe.unet, "disable_gradient_checkpointing"):
            model.pipe.unet.disable_gradient_checkpointing()
    else:
        from diffusers import AutoPipelineForInpainting, FluxFillPipeline
        from .native import NativeMagicDrag

        dtype = getattr(torch, cfg["training"].get("dtype", "float32") if training else cfg["inference_dtype"])
        kwargs = dict(torch_dtype=dtype, local_files_only=True)
        if cfg.get("variant"):
            kwargs["variant"] = cfg["variant"]
        if cfg["family"] == "sd":
            kwargs["safety_checker"] = None
        if cfg["family"] == "sdxl":
            kwargs["add_watermarker"] = False
        cls = FluxFillPipeline if cfg["family"] == "flux" else AutoPipelineForInpainting
        pipe = cls.from_pretrained(cfg["paths"]["model"], **kwargs).to(device)
        pipe.set_progress_bar_config(disable=True)
        if training:
            pipe.vae.to(dtype=torch.float32)
        model = NativeMagicDrag(pipe, native_config(cfg), device, training=training)
        if training and cfg["training"].get("gradient_checkpointing", False):
            model.network.enable_gradient_checkpointing()
    for name in MODULE_NAMES:
        getattr(model, name).train(training)
    if checkpoint:
        load_modules(model, checkpoint, cfg["backbone"], expected_sha256)
    return model


def parameters(model):
    return [
        p
        for name in MODULE_NAMES
        for p in getattr(model, name).parameters()
        if p.requires_grad
    ]


def inference_parameter_count(model):
    native = getattr(model, "native", getattr(model, "pipe", None))
    seen = set()
    count = 0
    for name in (
        "unet",
        "transformer",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "text_encoder_3",
    ):
        module = getattr(native, name, None)
        if module is None:
            continue
        for key, value in module.named_parameters():
            if "lora_" in key.lower():
                continue
            if id(value) not in seen:
                seen.add(id(value))
                count += value.numel()
    for value in parameters(model):
        if id(value) not in seen:
            seen.add(id(value))
            count += value.numel()
    return count
