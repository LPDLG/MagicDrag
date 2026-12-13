from types import SimpleNamespace
import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from magicdrag.models.components.injection import UNetFeatureInjector
from magicdrag.models.flux import FluxFeatureInjector
from magicdrag.models.components import (
    DeformationConditionEncoder,
    BoundaryLatentFusion,
)


class Block(nn.Module):
    out_channels = 8

    def forward(self, x):
        return x * 1.1


def test_conditioning_survives_gradient_recomputation():
    block = Block()
    injector = UNetFeatureInjector(SimpleNamespace(down_blocks=[block]), cond_dim=4)
    x = torch.randn(1, 8, 4, 4, requires_grad=True)
    context = torch.randn(1, 4, 4, 4, requires_grad=True)
    injector.set_active([context], None, None, 1.0, 0.0)
    injector.retain_for_backward = True
    y = checkpoint(block, x, use_reentrant=False)
    injector.clear_active()
    assert injector._active is not None
    y.square().mean().backward()
    assert context.grad.abs().sum() > 0
    assert injector.adapters[0].deform_shift.weight.grad.abs().sum() > 0
    injector.retain_for_backward = False
    injector.clear_active()
    injector.remove_hooks()
    assert injector._active is None and not block._forward_hooks


class FluxBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(8, 8)

    def forward(self, text, image):
        return text, image


def test_flux_injects_image_tokens_only_and_checks_grid():
    block = FluxBlock()
    injector = FluxFeatureInjector(
        SimpleNamespace(transformer_blocks=[block]),
        ["transformer_blocks.0"],
        cond_dim=4,
    )
    injector.grid = (2, 3)
    injector.set_active([torch.randn(1, 4, 2, 3)], None, None, 1.0, 0.0)
    text = torch.randn(1, 5, 8)
    image = torch.randn(1, 6, 8)
    out_text, out_image = block(text, image)
    assert out_text is text
    assert out_image.shape == image.shape and not torch.equal(out_image, image)
    with pytest.raises(RuntimeError, match="token count"):
        block(text, image[:, :5])
    injector.remove_hooks()


@pytest.mark.parametrize("channels", [4, 16])
def test_shared_modules_forward_backward_for_both_latent_widths(channels):
    encoder = DeformationConditionEncoder()
    boundary = BoundaryLatentFusion(latent_channels=channels)
    deform = encoder(torch.randn(1, 2, 16, 16))
    preview = torch.randn(1, channels, 16, 16)
    mask = torch.zeros(1, 1, 128, 128)
    mask[:, :, 32:96, 32:96] = 1
    ring, weight = boundary.compute_boundary_mask(mask, (16, 16))
    contexts, weights = boundary.build_feature_pyramid(
        preview, ring, weight, [x.shape[-2:] for x in deform["context_features"]]
    )
    fused = boundary(torch.randn_like(preview), preview, ring, weight, 0.8)
    loss = fused.square().mean() + sum(
        x.square().mean() for x in contexts + deform["context_features"]
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert encoder.input_proj[0].weight.grad.abs().sum() > 0
    assert boundary.fusion_net[-1].weight.grad.abs().sum() > 0
