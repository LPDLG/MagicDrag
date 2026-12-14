

import random
import numpy as np
import torch


def capture_rng():
    np_state = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=[
            np_state[0],
            np_state[1].tolist(),
            np_state[2],
            np_state[3],
            np_state[4],
        ],
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


class EpochSampler:
    def __init__(self, length, seed, epoch, offset=0):
        self.length, self.seed, self.epoch, self.offset = length, seed, epoch, offset

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.length, generator=g).tolist()
        yield from ((self.epoch, i) for i in indices[self.offset :])

    def __len__(self):
        return self.length - self.offset


def require_resume(state, run_id):
    if "training_state" not in state:
        raise ValueError(
            "Checkpoint does not contain exact resume state. Use --init-checkpoint for a new training run."
        )
    info = state["training_state"]
    if info["run_id"] != run_id:
        raise ValueError("Training resume identity mismatch")
    for key in (
        "optimizer",
        "scheduler",
        "rng",
        "epoch",
        "offset",
        "global_step",
        "best",
        "loss_sum",
        "loss_count",
    ):
        if key not in info:
            raise ValueError(f"Resume state missing {key}")
    return info
