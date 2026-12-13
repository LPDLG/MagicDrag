from __future__ import annotations

from .components.injection import UNetFeatureInjector


class FluxFeatureInjector(UNetFeatureInjector):


    def __init__(self, transformer, selections, cond_dim=64):
        self.selections = selections
        self.grid = None
        self.calls = 0
        super().__init__(transformer, cond_dim)
        if len(self.adapters) != len(selections) or not self.adapters:
            raise ValueError("FLUX injection targets were not installed")

    def _iter_target_modules(self, transformer):
        modules = []
        for name in self.selections:
            group, index = name.split(".")
            if group not in ("transformer_blocks", "single_transformer_blocks"):
                raise ValueError(f"Unsupported FLUX block: {name}")
            modules.append((name, getattr(transformer, group)[int(index)]))
        return modules

    def _infer_module_channels(self, module):
        return int(module.attn.to_q.in_features)

    def _apply_recursive(self, output, adapter):
        if self._active is None:
            return output
        if not isinstance(output, tuple) or len(output) != 2:
            raise RuntimeError("Expected Diffusers 0.35.2 block output (text, image)")
        text, image = output
        if image.ndim != 3 or self.grid is None:
            raise RuntimeError("Invalid FLUX image-token layout")
        h, w = self.grid
        if image.shape[1] != h * w or image.shape[-1] != adapter.hidden_channels:
            raise RuntimeError(
                "FLUX token count/hidden width does not match injection grid"
            )
        spatial = image.transpose(1, 2).reshape(image.shape[0], image.shape[2], h, w)
        result = super()._modulate_tensor(spatial, adapter).flatten(2).transpose(1, 2)
        self.calls += 1
        return text, result
