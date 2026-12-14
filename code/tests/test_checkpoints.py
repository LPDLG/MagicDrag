from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from magicdrag.config import load_config, validate_config
from magicdrag.models.checkpoints import inspect_checkpoint, load_modules


@pytest.mark.parametrize(
    "name,channels", [("sd15", 4), ("sd2", 4), ("sdxl", 4), ("flux_fill", 16)]
)
def test_bundled_trained_weights_load_strictly(project, name, channels):
    cfg = load_config(name, project)
    if not __import__("pathlib").Path(cfg["checkpoint"]).exists():
        pytest.skip("Trained weights distributed separately")
    report = inspect_checkpoint(cfg["checkpoint"], cfg["checkpoint_sha256"])
    assert report["latent_channels"] == channels
    assert report["adapter_parameters"] > 0
    assert not report["has_exact_resume_state"]


def test_checkpoint_identity_allows_only_path_provenance_change(tmp_path):
    identity = dict(
        model="/models/source",
        source="training",
        family="sd",
        latent_channels=4,
        scheduler={"prediction_type": "epsilon"},
    )
    modules = {
        name: torch.nn.Linear(2, 2)
        for name in ("deformation_encoder", "boundary_fusion", "unet_injector")
    }
    state = {name: module.state_dict() for name, module in modules.items()}
    state["identity"] = identity
    path = tmp_path / "weight.pt"
    torch.save(state, path)
    relocated = deepcopy(identity)
    relocated.update(model="/models/target", source="evaluation")
    model = SimpleNamespace(**modules, identity=lambda: relocated)
    load_modules(model, path, "sd2")
    with pytest.raises(ValueError, match="SHA256"):
        load_modules(model, path, "sd2", "wrong")
    relocated["scheduler"]["prediction_type"] = "v_prediction"
    with pytest.raises(ValueError, match="architecture"):
        load_modules(model, path, "sd2")


def test_checkpoint_state_layout_mismatch_is_not_silently_ignored(tmp_path):
    model = SimpleNamespace(
        **{
            n: torch.nn.Linear(2, 2)
            for n in ("deformation_encoder", "boundary_fusion", "unet_injector")
        }
    )
    state = {n: m.state_dict() for n, m in vars(model).items()}
    state["boundary_fusion"].pop("bias")
    torch.save(state, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_modules(model, tmp_path / "bad.pt", "sd15")


@pytest.mark.parametrize(
    "name,steps,epochs",
    [("sd15", 8, 800), ("sd2", 20, 800), ("sdxl", 16, 800), ("flux_fill", 20, 800)],
)
def test_configured_training_budgets(project, name, steps, epochs):
    cfg = load_config(name, project)
    assert cfg["steps"] == steps and cfg["training"]["epochs"] == epochs
    assert cfg["inference_dtype"] == "float16"
    cfg["training"]["microbatch_size"] = 7
    with pytest.raises(ValueError, match="divisible"):
        validate_config(cfg)
