import os
from pathlib import Path
import pickle
import numpy as np
from PIL import Image
import pytest
import torch

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
torch.set_num_threads(1)


@pytest.fixture
def project():
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def painting(tmp_path):
    root = tmp_path / "painting"
    for i in range(2):
        sample = root / f"case_{i}"
        sample.mkdir(parents=True)
        y, x = np.mgrid[:64, :80]
        image = np.stack(
            [(x * 3 + i) % 256, (y * 4) % 256, ((x + y) * 2) % 256], -1
        ).astype(np.uint8)
        target = image.copy()
        target[20:40, 20:40] = np.roll(target[20:40, 20:40], 2, axis=1)
        mask = np.zeros((64, 80), np.uint8)
        mask[12:52, 12:68] = 1
        Image.fromarray(image).save(sample / "original_image.png")
        Image.fromarray(target).save(sample / "result.png")
        with (sample / "meta_data_i4p.pkl").open("wb") as f:
            pickle.dump(
                dict(points=[[25, 28], [35, 30]], mask=mask, prompt="painting"), f
            )
    return root
