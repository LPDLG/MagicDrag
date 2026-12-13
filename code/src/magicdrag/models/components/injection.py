from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class FeatureInjectionAdapter(nn.Module):
    def __init__(self, hidden_channels: int, cond_dim: int):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.deform_scale = nn.Conv2d(cond_dim, hidden_channels, kernel_size=1)
        self.deform_shift = nn.Conv2d(cond_dim, hidden_channels, kernel_size=1)
        self.boundary_delta = nn.Conv2d(cond_dim, hidden_channels, kernel_size=1)
        self.boundary_gate = nn.Conv2d(cond_dim, hidden_channels, kernel_size=1)
        self.deform_gain = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))
        self.boundary_gain = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        for layer in [
            self.deform_scale,
            self.deform_shift,
            self.boundary_delta,
            self.boundary_gate,
        ]:
            nn.init.normal_(layer.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        deform_context: Optional[torch.Tensor],
        boundary_context: Optional[torch.Tensor],
        boundary_weight: Optional[torch.Tensor],
        deform_strength: float,
        boundary_strength: float,
    ) -> torch.Tensor:
        out = hidden
        if deform_context is not None and deform_strength > 0:
            scale = torch.tanh(self.deform_scale(deform_context))
            shift = torch.tanh(self.deform_shift(deform_context))
            gain = torch.sigmoid(
                self.deform_gain.to(dtype=hidden.dtype, device=hidden.device)
            )
            out = (
                out * (1.0 + gain * float(deform_strength) * scale)
                + gain * 0.5 * float(deform_strength) * shift
            )

        if boundary_context is not None and boundary_strength > 0:
            delta = torch.tanh(self.boundary_delta(boundary_context))
            gate = torch.sigmoid(self.boundary_gate(boundary_context))
            if boundary_weight is None:
                weight = 1.0
            else:
                weight = boundary_weight
            gain = torch.sigmoid(
                self.boundary_gain.to(dtype=hidden.dtype, device=hidden.device)
            )
            out = out + gain * float(boundary_strength) * gate * weight * delta
        return out


class UNetFeatureInjector(nn.Module):


    def __init__(self, unet: nn.Module, cond_dim: int = 64):
        super().__init__()
        self.cond_dim = cond_dim
        self.adapters = nn.ModuleList()
        self.module_names: List[str] = []
        self._hook_modules: List[nn.Module] = []
        self._hook_handles: List[Any] = []
        self._active: Optional[Dict[str, Any]] = None

        for name, module in self._iter_target_modules(unet):
            hidden_channels = self._infer_module_channels(module)
            if hidden_channels is None or hidden_channels <= 0:
                continue
            self.module_names.append(name)
            self._hook_modules.append(module)
            self.adapters.append(FeatureInjectionAdapter(hidden_channels, cond_dim))

        self.install_hooks()

    def _iter_target_modules(self, unet: nn.Module) -> List[Tuple[str, nn.Module]]:
        modules: List[Tuple[str, nn.Module]] = []
        for i, block in enumerate(list(getattr(unet, "down_blocks", []))):
            modules.append((f"down_{i}", block))
        mid_block = getattr(unet, "mid_block", None)
        if mid_block is not None:
            modules.append(("mid", mid_block))
        for i, block in enumerate(list(getattr(unet, "up_blocks", []))):
            modules.append((f"up_{i}", block))
        return modules

    def _infer_module_channels(self, module: nn.Module) -> Optional[int]:
        for attr in ("out_channels", "channels", "channel_out"):
            value = getattr(module, attr, None)
            if isinstance(value, int) and value > 0:
                return value
        resnets = getattr(module, "resnets", None)
        if resnets is not None and len(resnets) > 0:
            ref = resnets[-1]
            for attr in ("out_channels", "channels"):
                value = getattr(ref, attr, None)
                if isinstance(value, int) and value > 0:
                    return value
            conv2 = getattr(ref, "conv2", None)
            if conv2 is not None and hasattr(conv2, "out_channels"):
                return int(conv2.out_channels)
            conv1 = getattr(ref, "conv1", None)
            if conv1 is not None and hasattr(conv1, "out_channels"):
                return int(conv1.out_channels)
        proj_out = getattr(module, "proj_out", None)
        if proj_out is not None and hasattr(proj_out, "out_channels"):
            return int(proj_out.out_channels)
        return None

    def install_hooks(self) -> None:
        if self._hook_handles:
            return
        for idx, module in enumerate(self._hook_modules):
            handle = module.register_forward_hook(self._make_hook(idx))
            self._hook_handles.append(handle)

    def remove_hooks(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []

    def set_active(
        self,
        deform_contexts: Optional[List[torch.Tensor]],
        boundary_contexts: Optional[List[torch.Tensor]],
        boundary_weights: Optional[List[torch.Tensor]],
        deform_strength: float,
        boundary_strength: float,
    ) -> None:
        self._active = {
            "deform_contexts": deform_contexts,
            "boundary_contexts": boundary_contexts,
            "boundary_weights": boundary_weights,
            "deform_strength": float(deform_strength),
            "boundary_strength": float(boundary_strength),
        }

    def clear_active(self):
        if not getattr(self, "retain_for_backward", False):
            self._active = None

    def _select_context(
        self, spatial_size: Tuple[int, int], contexts: Optional[List[torch.Tensor]]
    ) -> Optional[torch.Tensor]:
        if not contexts:
            return None
        h, w = spatial_size
        best_index = 0
        best_score = None
        for i, context in enumerate(contexts):
            ch, cw = context.shape[-2:]
            score = abs(np.log((h + 1e-6) / (ch + 1e-6))) + abs(
                np.log((w + 1e-6) / (cw + 1e-6))
            )
            if best_score is None or score < best_score:
                best_score = score
                best_index = i
        return contexts[best_index]

    def _modulate_tensor(
        self, tensor: torch.Tensor, adapter: FeatureInjectionAdapter
    ) -> torch.Tensor:
        if self._active is None or tensor.dim() != 4:
            return tensor
        if tensor.shape[1] != adapter.hidden_channels:
            return tensor

        deform_context = self._select_context(
            tensor.shape[-2:], self._active.get("deform_contexts")
        )
        boundary_context = self._select_context(
            tensor.shape[-2:], self._active.get("boundary_contexts")
        )
        boundary_weight = self._select_context(
            tensor.shape[-2:], self._active.get("boundary_weights")
        )

        if deform_context is not None:
            deform_context = F.interpolate(
                deform_context,
                size=tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            deform_context = deform_context.to(device=tensor.device, dtype=tensor.dtype)
        if boundary_context is not None:
            boundary_context = F.interpolate(
                boundary_context,
                size=tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            boundary_context = boundary_context.to(
                device=tensor.device, dtype=tensor.dtype
            )
        if boundary_weight is not None:
            boundary_weight = F.interpolate(
                boundary_weight,
                size=tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            boundary_weight = boundary_weight.to(
                device=tensor.device, dtype=tensor.dtype
            )

        return adapter(
            tensor,
            deform_context=deform_context,
            boundary_context=boundary_context,
            boundary_weight=boundary_weight,
            deform_strength=self._active["deform_strength"],
            boundary_strength=self._active["boundary_strength"],
        )

    def _apply_recursive(self, output: Any, adapter: FeatureInjectionAdapter) -> Any:
        if torch.is_tensor(output):
            return self._modulate_tensor(output, adapter)
        if isinstance(output, tuple):
            return tuple(self._apply_recursive(x, adapter) for x in output)
        if isinstance(output, list):
            return [self._apply_recursive(x, adapter) for x in output]
        return output

    def _make_hook(self, idx: int):
        adapter = self.adapters[idx]

        def hook(module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
            if self._active is None:
                return output
            return self._apply_recursive(output, adapter)

        return hook
