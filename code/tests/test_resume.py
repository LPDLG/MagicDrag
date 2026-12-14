import os
import random
from copy import deepcopy
import numpy as np
import pytest
import torch
from magicdrag.runtime.io import run_lock, establish_run, process_alive, atomic_torch
from magicdrag.training.state import capture_rng, restore_rng, require_resume
from magicdrag.inference import commit_image, committed


def test_lock_never_terminates_live_owner(tmp_path):
    assert process_alive(os.getpid())
    with run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="active"):
            with run_lock(tmp_path):
                pass
        assert process_alive(os.getpid())
    assert not (tmp_path / ".lock").exists()


def test_run_identity_change_is_rejected(tmp_path):
    a = establish_run(tmp_path, dict(seed=42, weight="a"))
    assert establish_run(tmp_path, dict(seed=42, weight="a")) == a
    with pytest.raises(ValueError, match="changed"):
        establish_run(tmp_path, dict(seed=42, weight="b"))


def test_png_commit_detects_missing_modified_and_foreign(tmp_path):
    entry = dict(id="case", key="123")
    assert committed(tmp_path, entry, "run") is None
    row = commit_image(tmp_path, entry, np.zeros((10, 10, 3), np.uint8), "run", {})
    assert committed(tmp_path, entry, "run") == row
    with pytest.raises(ValueError, match="different"):
        committed(tmp_path, entry, "other")
    (tmp_path / row["image"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="modified"):
        committed(tmp_path, entry, "run")


def test_optimizer_scheduler_rng_roundtrip_reproduces_next_step(tmp_path):
    torch.manual_seed(1)
    random.seed(1)
    np.random.seed(1)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 10)

    def step():
        optimizer.zero_grad()
        x = torch.randn(4, 3) + random.random() + float(np.random.rand())
        loss = model(x).square().mean()
        loss.backward()
        optimizer.step()
        scheduler.step()
        return loss.detach().clone()

    step()
    state = dict(
        model=deepcopy(model.state_dict()),
        optimizer=deepcopy(optimizer.state_dict()),
        scheduler=scheduler.state_dict(),
        rng=capture_rng(),
    )
    atomic_torch(tmp_path / "state.pt", state)
    expected_loss = step()
    expected = deepcopy(model.state_dict())
    restored = torch.load(tmp_path / "state.pt", weights_only=True)
    model.load_state_dict(restored["model"])
    optimizer.load_state_dict(restored["optimizer"])
    scheduler.load_state_dict(restored["scheduler"])
    restore_rng(restored["rng"])
    assert torch.equal(step(), expected_loss)
    for name, value in model.state_dict().items():
        assert torch.equal(value, expected[name])


def test_checkpoint_without_training_state_cannot_resume():
    with pytest.raises(ValueError, match="exact resume state"):
        require_resume({"epoch": 5}, "x")
