

import torch
from ..runtime.io import sha256, atomic_torch

MODULE_NAMES = ("deformation_encoder", "boundary_fusion", "unet_injector")


def structural_identity(identity):

    return {k: v for k, v in identity.items() if k not in ("model", "source")}


def load_modules(model, path, backbone, expected_sha256=None):
    if expected_sha256 and sha256(path) != expected_sha256:
        raise ValueError(
            "Checkpoint SHA256 differs from the configured trained weights"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    if hasattr(model.deformation_encoder, "output_scale") and state.get("method_revision") != "main-en-pdf-20261213":
        raise ValueError(
            "Legacy checkpoint is incompatible with the current output heads and gates. "
            "Use a checkpoint trained with the current architecture."
        )
    for name in MODULE_NAMES:
        if name not in state:
            raise ValueError(f"Checkpoint lacks {name}")
    if "identity" in state:
        if not hasattr(model, "identity"):
            raise ValueError("Native-backbone checkpoint cannot be loaded as SD1.5")
        if structural_identity(state["identity"]) != structural_identity(
            model.identity()
        ):
            raise ValueError(
                "Checkpoint model/VAE/scheduler/injection architecture mismatch"
            )
    elif backbone != "sd15":
        raise ValueError(
            "Native backbone requires a checkpoint with structural identity"
        )
    else:
        config = state.get("meta", {}).get("config", {})
        if config and config.get("mechanism") != "full":
            raise ValueError(
                "Expected full N0 conditioning, not an ablation checkpoint"
            )
    for name in MODULE_NAMES:
        getattr(model, name).load_state_dict(state[name], strict=True)
    return state


def module_state(model):
    return {
        name: {
            k: v.detach().cpu() for k, v in getattr(model, name).state_dict().items()
        }
        for name in MODULE_NAMES
    }


def save_adapter(path, model, cfg, **metadata):
    value = module_state(model)
    value.update(format_version=3, method_revision="main-en-pdf-20261213",
                 backbone=cfg["backbone"], config=cfg, **metadata)
    if hasattr(model, "identity"):
        value["identity"] = model.identity()
    else:
        value["meta"] = {"config": {"mechanism": "full"}, "source": "unified MagicDrag"}
    atomic_torch(path, value)


def inspect_checkpoint(path, expected_sha256=None):

    from .components import DeformationConditionEncoder, BoundaryLatentFusion
    from .components.injection import FeatureInjectionAdapter

    digest = sha256(path)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Bundled checkpoint hash mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    latent_channels = int(
        state["boundary_fusion"]["boundary_encoder.0.weight"].shape[1]
    )
    encoder = DeformationConditionEncoder(latent_channels=latent_channels)
    boundary = BoundaryLatentFusion(latent_channels=latent_channels)
    compatible = state.get("method_revision") == "main-en-pdf-20261213"
    if compatible:
        encoder.load_state_dict(state["deformation_encoder"], strict=True)
    else:

        old = state["deformation_encoder"]
        shared = {k: v for k, v in old.items() if k in encoder.state_dict()}
        missing, unexpected = encoder.load_state_dict(shared, strict=False)
        assert set(missing) == {"output_scale.weight", "output_scale.bias", "output_shift.weight", "output_shift.bias", "output_gain"}
        assert not unexpected
    boundary.load_state_dict(state["boundary_fusion"], strict=True)
    injection = state["unet_injector"]
    indices = sorted(
        {int(k.split(".")[1]) for k in injection if k.startswith("adapters.")}
    )
    assert indices == list(range(len(indices)))
    channels = []
    for i in indices:
        prefix = f"adapters.{i}."
        data = {
            k[len(prefix) :]: v for k, v in injection.items() if k.startswith(prefix)
        }
        ch = data["deform_shift.weight"].shape[0]
        adapter = FeatureInjectionAdapter(ch, 64)
        adapter.load_state_dict(data, strict=True)
        channels.append(ch)
    if "identity" in state:
        assert channels == state["identity"]["injection_channels"]
        assert latent_channels == state["identity"]["latent_channels"]
    return {
        "path": str(path),
        "compatible_with_manuscript": compatible,
        "sha256": digest,
        "latent_channels": latent_channels,
        "injection_channels": channels,
        "adapter_parameters": sum(
            v.numel() for name in MODULE_NAMES for v in state[name].values()
        ),
        "has_exact_resume_state": "training_state" in state,
    }
