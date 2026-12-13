from types import SimpleNamespace
import pytest
import torch
from magicdrag.models.native import NativeTrainingObjective, FlowTrainingSchedule


@pytest.mark.parametrize(
    "family,kind",
    [("sd", "epsilon"), ("sd", "v_prediction"), ("sdxl", "sample"), ("flux", "flow")],
)
def test_training_target_decodes_back_to_clean_latent(family, kind):
    obj = object.__new__(NativeTrainingObjective)
    obj.core = SimpleNamespace(family=family)
    if family == "flux":
        obj.noise_scheduler = FlowTrainingSchedule()
    else:
        obj.noise_scheduler = SimpleNamespace(
            alphas_cumprod=torch.linspace(0.99, 0.01, 1000),
            config=SimpleNamespace(prediction_type=kind),
        )
    t = torch.tensor([0, 450, 999])
    target = torch.randn(3, 16 if family == "flux" else 4, 4, 4)
    current = torch.randn_like(target)
    prediction = obj._compute_epsilon_target(current, target, t)
    recovered = obj._predict_x0(current, prediction, t)
    torch.testing.assert_close(recovered, target, rtol=1e-5, atol=3e-6)
