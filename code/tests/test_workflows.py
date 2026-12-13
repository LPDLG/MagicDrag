from copy import deepcopy
from pathlib import Path
import pytest
import torch
from torch import nn
from magicdrag.config import load_config
from magicdrag.runtime.io import atomic_json, sha256, read_json

RESOURCES = dict(threads=1, workers=2, prefetch=1, cpu_budget=3)


class TinyInjector(nn.Linear):
    def __init__(self):
        super().__init__(1, 1)

    def clear_active(self):
        pass

    def remove_hooks(self):
        pass


class TinyModel:


    def __init__(self):
        self.deformation_encoder = nn.Linear(1, 1)
        self.boundary_fusion = nn.Linear(1, 1)
        self.unet_injector = TinyInjector()
        self.dtype = torch.float32

    def compute_loss(self, batch):
        x = batch["warped_image"].mean().reshape(1, 1) + torch.randn(1, 1)
        for name in ("deformation_encoder", "boundary_fusion", "unet_injector"):
            x = getattr(self, name)(x)
        loss = (x - batch["reference_image"].mean()).square().mean()
        return loss, dict(total=loss.item())

    def _generate_eval_images(self, batch, steps):
        return batch["warped_image"]


def configure(project, painting, tmp_path):
    cfg = load_config("sd15", project)
    cfg["image_size"] = 64
    cfg["paths"].update(
        train_data=str(painting), eval_data=str(painting), model=str(tmp_path / "base")
    )
    atomic_json(tmp_path / "base/model_index.json", {"test_double": True})
    for key in ("lcm_lora", "taesd"):
        cfg["paths"][key] = str(tmp_path / key)
        atomic_json(tmp_path / key / "config.json", {"test_double": True})
    checkpoint = tmp_path / "weight.pt"
    checkpoint.write_bytes(b"test-double")
    cfg["checkpoint"] = str(checkpoint)
    cfg["checkpoint_sha256"] = sha256(checkpoint)
    return cfg


def test_inference_then_saved_metrics_and_resume_without_regeneration(
    project, painting, tmp_path, monkeypatch
):
    from magicdrag import inference
    from magicdrag.models import factory
    from magicdrag.evaluation.runner import evaluate

    cfg = configure(project, painting, tmp_path)
    calls = []
    monkeypatch.setattr(
        factory, "create_model", lambda *a, **k: calls.append(1) or TinyModel()
    )
    run = tmp_path / "run"
    inference.infer(cfg, run, "cpu", RESOURCES)
    originals = {p: p.read_bytes() for p in (run / "images").rglob("*.png")}
    inference.infer(cfg, run, "cpu", RESOURCES)
    assert len(calls) == 1 and len(originals) == 2
    assert all(p.read_bytes() == b for p, b in originals.items())
    evaluate(cfg, run, "cpu", RESOURCES, pixel_only=True)
    assert read_json(run / "metrics/complete.json")["complete"]
    summary = (run / "metrics/summary.csv").read_bytes()
    evaluate(cfg, run, "cpu", RESOURCES, pixel_only=True)
    assert (run / "metrics/summary.csv").read_bytes() == summary
    assert (
        "disabled_explicitly"
        in next((run / "metrics/samples").glob("*.json")).read_text()
    )
    wrong = deepcopy(cfg)
    wrong["backbone"] = "sd2"
    with pytest.raises(ValueError, match="backbone"):
        evaluate(wrong, run, "cpu", RESOURCES, True)


def test_training_interrupted_after_commit_matches_uninterrupted(
    project, painting, tmp_path, monkeypatch
):
    from magicdrag.training import runner

    cfg = configure(project, painting, tmp_path)
    cfg["training"].update(
        epochs=2, batch_size=2, microbatch_size=1, checkpoint_every=1
    )
    monkeypatch.setattr(runner, "create_model", lambda *a, **k: TinyModel())
    full = tmp_path / "full"
    partial = tmp_path / "partial"
    runner.train(cfg, full, "cpu", RESOURCES)
    real_write = runner.atomic_json

    def interrupt(path, value):
        if Path(path).parent.name == "steps":
            raise RuntimeError("simulated power loss after checkpoint commit")
        real_write(path, value)

    monkeypatch.setattr(runner, "atomic_json", interrupt)
    with pytest.raises(RuntimeError, match="simulated"):
        runner.train(cfg, partial, "cpu", RESOURCES)
    monkeypatch.setattr(runner, "atomic_json", real_write)
    runner.train(cfg, partial, "cpu", RESOURCES, resume=True)
    a = torch.load(full / "checkpoints/final.pt", weights_only=True)
    b = torch.load(partial / "checkpoints/final.pt", weights_only=True)
    for name in ("deformation_encoder", "boundary_fusion", "unet_injector"):
        for key in a[name]:
            assert torch.equal(a[name][key], b[name][key]), (name, key)
    assert a["training_state"]["global_step"] == b["training_state"]["global_step"] == 2
    assert a["training_state"]["scheduler"] == b["training_state"]["scheduler"]
    with pytest.raises(FileExistsError):
        runner.train(cfg, partial, "cpu", RESOURCES)
