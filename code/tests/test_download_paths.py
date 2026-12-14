import importlib.util
import json
from pathlib import Path

import pytest

from magicdrag.config import load_config


def downloader(project):
    spec = importlib.util.spec_from_file_location("download_models", project / "sh/download.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_paths_match_model_loader(project):
    module = downloader(project)
    root = project.parent / "MagicDrag_models"
    paths = module.model_paths(root)
    for name in module.BACKBONES:
        cfg = load_config(name, project, paths=project / "paths.example.json")
        assert cfg["paths"]["model"] == str(Path(paths["base_models"][name]).resolve())
        assert cfg["checkpoint"] == str(Path(paths["checkpoints"][name]).resolve())
        assert cfg["checkpoint_sha256"]


def test_custom_root_updates_checkpoint_paths(project, tmp_path, monkeypatch):
    module = downloader(project)
    local = tmp_path / "code"
    local.mkdir()
    (local / "paths.local.json").write_text(json.dumps({"train_data": "/my/data", "md_model": "/my/dift", "checkpoints": {"sd15": "/models/checkpoint.pt"}}))
    monkeypatch.setattr(module, "PROJECT", local)
    module.write_paths(tmp_path / "assets")
    paths = json.loads((local / "paths.local.json").read_text())
    assert paths["train_data"] == "/my/data"
    assert paths["md_model"] == "/my/dift"
    assert paths["checkpoints"]["sd15"] == str(tmp_path / "assets/checkpoints/magicdrag_sd15_best.pt")
    assert set(paths) == {"train_data", "md_model", "base_models", "lcm_lora", "taesd", "checkpoints"}


def test_download_refuses_project_internal_directory(project):
    module = downloader(project)
    with pytest.raises(SystemExit):
        module.main(["--model-root", str(project / "models"), "--dry-run"])
