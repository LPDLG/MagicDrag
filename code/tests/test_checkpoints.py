from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import json
import pytest
import torch
from magicdrag.config import load_config, validate_config
from magicdrag.models.checkpoints import inspect_checkpoint, load_modules


@pytest.mark.parametrize(
    "name,channels", [("sd15", 4), ("sd2", 4), ("sdxl", 4), ("flux_fill", 16)]
)
def test_legacy_archives_have_expected_layout(project, name, channels):
    cfg = load_config(name, project)
    paths_file = Path(cfg['paths_file'])
    paths = json.loads(paths_file.read_text(encoding='utf-8-sig'))
    path = (paths_file.parent / paths['legacy_checkpoints'][name]).resolve()
    metadata = json.loads((project / 'configs/weights_manifest.json').read_text())
    if not path.exists():
        pytest.skip("Trained weights distributed separately")
    report = inspect_checkpoint(path, metadata[name]['sha256'])
    assert report["latent_channels"] == channels
    assert report["adapter_parameters"] > 0
    assert not report["has_exact_resume_state"]


def test_checkpoint_identity_allows_only_path_provenance_change(tmp_path):
    identity = dict(
        model="/old/model",
        source="old prose",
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
    new = deepcopy(identity)
    new.update(model="/new/model", source="new prose")
    model = SimpleNamespace(**modules, identity=lambda: new)
    load_modules(model, path, "sd2")
    with pytest.raises(ValueError, match="SHA256"):
        load_modules(model, path, "sd2", "wrong")
    new["scheduler"]["prediction_type"] = "v_prediction"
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
def test_presets_follow_manuscript_training_and_native_samplers(project, name, steps, epochs):
    cfg = load_config(name, project)
    assert cfg["steps"] == steps and cfg["training"]["epochs"] == epochs
    assert cfg["inference_dtype"] == "float16"
    assert cfg["training"]["dtype"] == "float32"
    assert cfg["evaluation_dtype"] == "float32"
    assert cfg["variant"] is None
    assert cfg["image_size"] == 512
    assert cfg["training"]["batch_size"] == cfg["training"]["microbatch_size"] == 3
    cfg["training"]["microbatch_size"] = 7
    with pytest.raises(ValueError, match="divisible"):
        validate_config(cfg)
