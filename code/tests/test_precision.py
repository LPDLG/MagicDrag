import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from magicdrag.config import load_config, validate_config
from magicdrag.models import factory, native, sd15
from magicdrag.runtime.precision import configure_fp32


@pytest.mark.parametrize("name", ("sd15", "sd2", "sdxl", "flux_fill"))
@pytest.mark.parametrize("training", (False, True))
def test_factory_uses_fp32_training_and_fp16_inference(project, monkeypatch, name, training):
    calls = []

    class Pipeline:
        def __init__(self):
            self.unet = nn.Linear(1, 1)
            self.unet.enable_gradient_checkpointing = lambda: None
            self.vae = nn.Linear(1, 1)

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append(kwargs)
            return cls()

        def to(self, device):
            return self

        def set_progress_bar_config(self, **kwargs):
            pass

    class Model:
        def __init__(self, pipe=None, config=None, device=None, training=False, **kwargs):
            if kwargs:
                calls.append(kwargs)
            self.pipe = pipe or Pipeline()
            self.network = self.pipe.unet
            for module in factory.MODULE_NAMES:
                setattr(self, module, nn.Linear(1, 1))

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(AutoPipelineForInpainting=Pipeline, FluxFillPipeline=Pipeline))
    monkeypatch.setattr(sd15, "SD15MagicDrag", Model)
    monkeypatch.setattr(native, "NativeMagicDrag", Model)
    model = factory.create_model(load_config(name, project), "cpu", training=training)
    assert calls[0].get("dtype", calls[0].get("torch_dtype")) == (torch.float32 if training else torch.float16)
    assert "variant" not in calls[0]
    assert all(p.dtype == torch.float32 for p in factory.parameters(model))


def test_fp32_config_rejects_half_training_and_weight_variant(project):
    cfg = load_config("sdxl", project)
    cfg["inference_dtype"] = "float32"
    cfg["variant"] = "fp16"
    with pytest.raises(ValueError, match="weight variant"):
        validate_config(cfg)
    cfg["variant"] = None
    cfg["training"]["dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="Training requires"):
        validate_config(cfg)


def test_fp32_backend_policy_disables_tf32():
    configure_fp32()
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
        assert torch.backends.cudnn.conv.fp32_precision == "ieee"
    else:
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
