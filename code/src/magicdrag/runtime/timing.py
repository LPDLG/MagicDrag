

from contextlib import contextmanager
from time import perf_counter


class Timer:
    def __init__(self, device="cpu"):
        self.device = device
        self.stages = {}

    def synchronize(self):
        if str(self.device).startswith("cuda"):
            import torch

            torch.cuda.synchronize(self.device)

    @contextmanager
    def scope(self, name, synchronize=True):
        if synchronize:
            self.synchronize()
        start = perf_counter()
        try:
            yield
        finally:
            if synchronize:
                self.synchronize()
            self.stages[name] = self.stages.get(name, 0.0) + perf_counter() - start


def memory(device, reset=False):
    if not str(device).startswith("cuda"):
        return {
            k: 0
            for k in (
                "allocated_bytes",
                "reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
                "device_free_bytes",
                "device_total_bytes",
            )
        }
    import torch

    if reset:
        torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    return dict(
        allocated_bytes=torch.cuda.memory_allocated(device),
        reserved_bytes=torch.cuda.memory_reserved(device),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        device_free_bytes=free,
        device_total_bytes=total,
    )
