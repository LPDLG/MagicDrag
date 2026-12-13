

from concurrent.futures import ProcessPoolExecutor
from collections import deque
import multiprocessing
import os
import random


def configure(threads=2, workers=2, prefetch=2, cpu_budget=6):
    if min(threads, workers, prefetch, cpu_budget) < 1:
        raise ValueError(
            "threads/workers/prefetch/cpu-budget must be positive; workers=0 is not a production default"
        )
    available = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    if threads + workers > min(cpu_budget, available):
        raise ValueError(
            f"CPU budget exceeded: main threads {threads} + {workers} single-thread workers, available/budget {min(cpu_budget, available)}"
        )
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = str(threads)
    import torch
    import cv2
    from .precision import configure_fp32

    configure_fp32()
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cv2.setNumThreads(1)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return dict(
        threads=threads, workers=workers, prefetch=prefetch, cpu_budget=cpu_budget
    )


def worker_init(worker_id=0):
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    import torch
    import numpy as np
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def bounded_map(function, items, workers=2, capacity=4):

    if workers < 1 or capacity < 1:
        raise ValueError("Positive worker count and queue capacity required")
    iterator = iter(items)

    previous = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    }
    for key in previous:
        os.environ[key] = "1"
    try:
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=worker_init,
        ) as pool:
            pending = deque()
            for _ in range(capacity):
                try:
                    pending.append(pool.submit(function, next(iterator)))
                except StopIteration:
                    break
            while pending:
                result = pending.popleft().result()
                try:
                    pending.append(pool.submit(function, next(iterator)))
                except StopIteration:
                    pass
                yield result
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def seed_all(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
