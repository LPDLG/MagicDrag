import importlib.util
import json
from pathlib import Path

import pytest

from magicdrag.config import load_config


def downloader(project):
    spec = importlib.util.spec_from_file_location('download_models', project / 'sh/download.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_download_paths_match_model_loader(project):
    module = downloader(project)
    root = project.parent / 'MagicDrag_models'
    paths = module.model_paths(root)
    for name in module.BACKBONES:
        cfg = load_config(name, project, paths=project / 'paths.example.json')
        assert cfg['paths']['model'] == str(Path(paths['base_models'][name]).resolve())
        assert cfg['checkpoint'] != paths['legacy_checkpoints'][name]
        assert cfg['checkpoint'].endswith(str(Path(f'{name}_train/checkpoints/best.pt')))
        assert cfg['checkpoint_sha256'] is None
        assert project not in Path(cfg['checkpoint']).parents


def test_custom_root_preserves_current_checkpoint_and_configures_archives(project, tmp_path, monkeypatch):
    module = downloader(project)
    local = tmp_path / 'code'
    local.mkdir()
    (local / 'paths.local.json').write_text(json.dumps({'train_data': '/my/data', 'md_model': '/my/dift', 'alexnet': '/my/alexnet', 'checkpoints': {'sd15': '/new/training/best.pt'}}))
    monkeypatch.setattr(module, 'PROJECT', local)
    module.write_paths(tmp_path / 'assets')
    paths = json.loads((local / 'paths.local.json').read_text())
    assert paths['train_data'] == '/my/data'
    assert paths['md_model'] == '/my/dift'
    assert paths['legacy_checkpoints']['sd15'] == str(tmp_path / 'assets/checkpoints/magicdrag_sd15_best.pt')
    assert paths['checkpoints']['sd15'] == '/new/training/best.pt'
    cfg = load_config('sd15', project, paths=local / 'paths.local.json')
    assert cfg['checkpoint'] == str((local / paths['checkpoints']['sd15']).resolve())


def test_download_refuses_project_internal_directory(project):
    module = downloader(project)
    with pytest.raises(SystemExit):
        module.main(['--model-root', str(project / 'models'), '--dry-run'])


def test_weight_download_detects_corrupt_files(project, tmp_path):
    module = downloader(project)
    checkpoint = tmp_path / 'checkpoints/magicdrag_sd15_best.pt'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'incomplete')
    with pytest.raises(RuntimeError, match='SHA-256 mismatch'):
        module.validate('weights', tmp_path)
