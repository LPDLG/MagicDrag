from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from magicdrag.models.sd15 import SD15MagicDrag
from magicdrag.models.settings import ConditioningSettings
from magicdrag.models.components import DeformationConditionEncoder, BoundaryLatentFusion
from magicdrag.models.components.injection import FeatureInjectionAdapter
from magicdrag.models.components.priors import refine_mask_with_drag_prior
from magicdrag.models.checkpoints import load_modules, save_adapter
from magicdrag.models.native import NativeMagicDrag
from magicdrag.training.objective import MagicDragObjective
from magicdrag.models.components.priors import compute_drag_soft_region_prior


def test_empty_drag_uses_same_prior_as_native_inference():
    model = SimpleNamespace(device='cpu', dtype=torch.float32, ablation=ConditioningSettings())
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., 10:22, 10:22] = 1
    points = torch.empty(1, 0, 2)
    data = dict(handle_points=points, target_points=points, point_count=torch.tensor([0]))
    field, region, path, boundary = MagicDragObjective._build_batch_guidance(model, data, mask)
    expected = compute_drag_soft_region_prior(points[0].numpy(), points[0].numpy(), mask[0, 0].numpy(), (32, 32))
    assert torch.count_nonzero(field) == 0
    torch.testing.assert_close(region, expected.soft_region)
    torch.testing.assert_close(path, expected.path_heatmap)
    torch.testing.assert_close(boundary, expected.soft_boundary)
    assert boundary.sum() > 0


def test_output_ablation_does_not_disable_feature_modulation():
    model = SimpleNamespace(ablation=replace(ConditioningSettings(), use_deform_output_guidance=False))
    assert MagicDragObjective._effective_deform_guidance_scale(model) == 0
    assert MagicDragObjective._effective_deform_hook_strength(model) == 1
    model.ablation = replace(model.ablation, use_deform_hook=False)
    assert MagicDragObjective._effective_deform_hook_strength(model) == 0


def test_sd15_rejects_unimplemented_ablation_before_loading_base():
    with pytest.raises(ValueError, match='full manuscript configuration'):
        SD15MagicDrag(output_dir='unused', ablation='unknown')


def test_hgdr_retains_pixel_magnitude_and_has_channel_matched_heads():
    encoder = DeformationConditionEncoder()
    captured = []
    hook = encoder.input_proj.register_forward_pre_hook(lambda m, args: captured.append(args[0].detach()))
    field = torch.zeros(1, 2, 8, 8)
    field[:, 0] = 30
    field[:, 1] = 40
    result = encoder(field)
    hook.remove()
    torch.testing.assert_close(captured[0][:, 0], torch.full((1, 8, 8), .75))
    torch.testing.assert_close(captured[0][:, 1], torch.ones(1, 8, 8))
    torch.testing.assert_close(captured[0][:, 2], torch.full((1, 8, 8), 50.0))
    assert len(result['context_features']) == 4
    assert result['scales'][0].shape == (1, 4, 8, 8)
    assert result['shifts'][0].shape == (1, 4, 8, 8)
    loss = result['output_gain'] * (result['scales'][0].square().sum() + result['shifts'][0].square().sum())
    loss.backward()
    assert encoder.output_gain.grad.abs() > 0
    assert encoder.output_scale.weight.grad.abs().sum() > 0


def test_feature_modulation_matches_bounded_equation_12():
    adapter = FeatureInjectionAdapter(2, 1)
    with torch.no_grad():
        for layer in [adapter.deform_scale, adapter.deform_shift, adapter.boundary_delta, adapter.boundary_gate]:
            layer.weight.zero_()
            layer.bias.fill_(2)
        adapter.deform_gain.fill_(-1)
        adapter.boundary_gain.fill_(1)
    y = torch.full((1, 2, 2, 2), 3.0)
    c = torch.zeros(1, 1, 2, 2)
    g = torch.full_like(c, .4)
    out = adapter(y, c, c, g, 1.0, .6)
    tanh2, sig2 = torch.tensor(2.).tanh(), torch.tensor(2.).sigmoid()
    expected = y * (1 + torch.tensor(-1.).sigmoid() * tanh2) + .5 * torch.tensor(-1.).sigmoid() * tanh2
    expected += .6 * torch.tensor(1.).sigmoid() * g * sig2 * tanh2
    torch.testing.assert_close(out, expected)


def test_boundary_fusion_is_noise_scaled_and_bounded():
    layer = BoundaryLatentFusion()
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.fusion_net[-1].bias.fill_(2)
    z = torch.randn(2, 4, 8, 8)
    mask = torch.ones(2, 1, 8, 8)
    noise = torch.tensor([0., .6]).reshape(2, 1, 1, 1)
    out = layer(z, torch.zeros_like(z), mask, mask, fusion_strength=.8, noise_level=noise)
    expected = z + noise * .8 * .5 * .5 * torch.tensor(2.).tanh()
    torch.testing.assert_close(out, expected)


def test_bilinear_prior_does_not_change_nearest_effective_mask():
    mask = torch.zeros(1, 1, 2, 2)
    mask[..., 0, 0] = 1
    refined, _, _ = refine_mask_with_drag_prior(mask, mask, mask, region_prior_latent=torch.ones_like(mask))
    torch.testing.assert_close(refined, mask)


class Schedule:
    config = SimpleNamespace(num_train_timesteps=4)
    alphas_cumprod = torch.tensor([.99, .81, .64, .36])
    init_noise_sigma = 2.0

    def add_noise(self, target, noise, t):
        self.target, self.noise = target.clone(), noise.clone()
        a = self.alphas_cumprod[t].reshape(-1, 1, 1, 1)
        self.noisy = a.sqrt() * target + (1 - a).sqrt() * noise
        return self.noisy

    def scale_model_input(self, x, t):
        return x

    def set_timesteps(self, count, device=None):
        self.timesteps = torch.tensor([3, 1])
        self.samples = []

    def step(self, pred, t, sample, return_dict=False):
        self.samples.append(sample.clone())
        return (sample * .75,)


class Denoiser(nn.Module):
    config = SimpleNamespace(in_channels=9)

    def forward(self, x, t, **kwargs):
        self.input = x
        return (x[:, :4] * .1,)


class TinyObjective(SD15MagicDrag):
    def __init__(self):
        self.device, self.dtype = 'cpu', torch.float32
        self.ablation, self.edit_mask_rho = ConditioningSettings(), .6
        self.noise_scheduler = Schedule()
        self.pipe = SimpleNamespace(unet=Denoiser(), scheduler=Schedule())
        self.prompt_embeds = torch.zeros(1, 1, 1)
        self.deformation_encoder = DeformationConditionEncoder()
        self.boundary_fusion = BoundaryLatentFusion()
        self.unet_injector = SimpleNamespace(set_active=lambda **kwargs: None, clear_active=lambda: None)

    def encode_image(self, image, already_normalized=False):
        x = image if already_normalized else image * 2 - 1
        x = F.avg_pool2d(x, 8)
        return torch.cat([x, x[:, :1]], dim=1)

    def decode_latent_train(self, latent):
        self.decoded_latent = latent
        return F.interpolate(latent[:, :3], scale_factor=8)

    def _build_batch_guidance(self, batch, mask):
        return (torch.ones(mask.shape[0], 2, *mask.shape[-2:]) * 20,
                torch.ones_like(mask) * .6, torch.ones_like(mask) * .3, torch.ones_like(mask) * .2)

    def _predict_x0(self, current, pred, t):
        self.clean_input, self.prediction = current, pred
        return super()._predict_x0(current, pred, t)


def batch():
    mask = torch.zeros(1, 1, 64, 64)
    mask[..., :32, :32] = 1
    return dict(original_image=torch.zeros(1, 3, 64, 64),
                warped_image=torch.full((1, 3, 64, 64), .4),
                reference_image=torch.full((1, 3, 64, 64), .8), inpaint_mask=mask)


def test_training_composite_target_unchanged_noise_and_no_preservation():
    model, data = TinyObjective(), batch()
    torch.manual_seed(77)
    loss, details = model.compute_loss(data)
    mask = F.interpolate(torch.maximum(data['inpaint_mask'], torch.full_like(data['inpaint_mask'], .36)), (8, 8), mode='nearest')
    expected = model.encode_image(data['reference_image']) * mask + model.encode_image(data['warped_image']) * (1 - mask)
    torch.testing.assert_close(model.noise_scheduler.target, expected)
    torch.testing.assert_close(model.clean_input, model.noise_scheduler.noisy)
    torch.testing.assert_close(torch.tensor(details['noise']), F.smooth_l1_loss(model.prediction, model.noise_scheduler.noise))
    assert not torch.equal(model.pipe.unet.input[:, :4], model.clean_input)
    loss.backward()
    assert model.deformation_encoder.output_shift.weight.grad.abs().sum() > 0
    model.ablation = replace(model.ablation, soft_preserve_strength=0.)
    torch.manual_seed(77)
    loss2, _ = model.compute_loss(data)
    torch.testing.assert_close(loss2, loss)


def test_sampler_keeps_raw_state_and_uses_fixed_noise_at_next_timestep():
    model, data = TinyObjective(), batch()
    torch.manual_seed(9)
    model._generate_eval_images(data, 2)
    first, second = model.pipe.scheduler.samples
    initial_noise = first / model.pipe.scheduler.init_noise_sigma
    preview = model.encode_image(data['warped_image'])
    mask = F.interpolate(torch.maximum(data['inpaint_mask'], torch.full_like(data['inpaint_mask'], .36)), (8, 8), mode='nearest')
    w = .35 * (1 - mask).square()
    reference = .81 ** .5 * preview + (1 - .81) ** .5 * initial_noise
    torch.testing.assert_close(second, first * .75 * (1 - w) + reference * w)
    torch.testing.assert_close(model.decoded_latent, second * .75 * (1 - w) + preview * w)


def test_output_prediction_uses_same_scalar_gain_for_scale_and_shift():
    model = TinyObjective()
    prediction = torch.full((1, 4, 2, 2), 2.)
    condition = dict(scales=[torch.full_like(prediction, .3)],
                     shifts=[torch.full_like(prediction, -.4)], output_gain=torch.tensor(.7))
    corrected = model._apply_deformation_guidance(prediction, condition, 1.2)
    torch.testing.assert_close(corrected, prediction * (1 + 1.2 * .7 * .3) - 1.2 * .7 * .4)


def test_sampler_returns_decoded_result_without_binary_pixel_replacement():
    model, data = TinyObjective(), batch()
    torch.manual_seed(9)
    with torch.no_grad():
        result = model._generate_eval_images(data, 2)
    expected = F.interpolate(model.decoded_latent[:, :3], scale_factor=8)
    expected = ((expected + 1) / 2).clamp(0, 1).mul(255).round().div(255)
    torch.testing.assert_close(result, expected)
    outside = (1 - data['inpaint_mask']).expand_as(result)
    assert ((result - data['warped_image']).abs() * outside).max() > 0


def test_native_hooks_do_not_replace_scheduler_sample_with_conditioned_input():
    core = object.__new__(NativeMagicDrag)
    core.family = 'sd'
    raw = torch.full((1, 4, 2, 2), 3.)
    noise = torch.ones_like(raw)
    seen = []
    def scheduler_step(output, timestep, sample, **kwargs):
        seen.append(sample.clone())
        return (sample + 1,)
    schedule = SimpleNamespace(timesteps=torch.tensor([2., 1.]), sigmas=torch.tensor([1., .5, 0.]),
                               scale_model_input=lambda x, t: x, step=scheduler_step)
    core.network = SimpleNamespace(forward=lambda **kwargs: (raw,))
    core.native = SimpleNamespace(scheduler=schedule, prepare_latents=lambda: (raw, noise),
                                  prepare_mask_latents=lambda mask, masked_image: (mask, masked_image))
    core.state = dict(mask=torch.zeros(1, 1, 2, 2), preview=torch.ones_like(raw))
    core.unet_injector = SimpleNamespace(clear_active=lambda: None)
    core.fuse = lambda z, t: z + 5
    core.correct = lambda pred: pred
    with core.sampling_hooks(torch.zeros(1, 1, 16, 16), torch.zeros(1, 3, 16, 16)):
        core.native.prepare_latents()
        conditioned = schedule.scale_model_input(raw, torch.tensor(2.))
        torch.testing.assert_close(conditioned, raw + 5)
        result = schedule.step(raw, torch.tensor(2.), raw)[0]
        torch.testing.assert_close(seen[0], raw)
        torch.testing.assert_close(result, (raw + 1) * .65 + (1 + .5 * noise) * .35)
    assert schedule.step is scheduler_step


def test_new_checkpoint_roundtrip_and_legacy_refusal(tmp_path):
    model = TinyObjective()
    model.unet_injector = nn.Linear(1, 1)
    path = tmp_path / 'aligned.pt'
    save_adapter(path, model, {'backbone': 'sd15'})
    load_modules(model, path, 'sd15')
    state = torch.load(path, weights_only=True)
    state.pop('method_revision')
    torch.save(state, path)
    with pytest.raises(ValueError, match='Legacy checkpoint'):
        load_modules(model, path, 'sd15')


@pytest.mark.parametrize('family', ['sd', 'flux'])
def test_native_noise_matched_reference_and_clean_terminal(family):
    core = object.__new__(NativeMagicDrag)
    core.family = family
    core.native = SimpleNamespace(scheduler=SimpleNamespace(timesteps=torch.tensor([9., 4.]), sigmas=torch.tensor([1., .3, 0.])))
    value = torch.zeros(1, 4, 2, 2)
    core.state = dict(preview=torch.ones_like(value) * 2, initial_noise=torch.ones_like(value) * 3)
    expected = torch.ones_like(value) * (2.9 if family == 'sd' else 2.3)
    torch.testing.assert_close(core._reference_after_step(0, value), expected)
    torch.testing.assert_close(core._reference_after_step(1, value), core.state['preview'])
