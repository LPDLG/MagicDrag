from types import SimpleNamespace

import numpy as np
from PIL import Image

from magicdrag.data import geometry
from magicdrag.inference import native_edit
from magicdrag.runtime.timing import Timer


def test_native_output_does_not_replace_pixels_outside_mask(monkeypatch):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:32, 16:32] = 1
    points = np.array([[20., 20.], [24., 24.]], dtype=np.float32)
    empty_points = np.empty((0, 2), dtype=np.int64)
    monkeypatch.setattr(geometry, 'bi_warp', lambda *args: (empty_points, empty_points, mask))
    model = SimpleNamespace(generate=lambda *args: Image.fromarray(np.full_like(image, 123)))
    result, empty = native_edit(model, image, mask, points, {'kernel': 5, 'image_size': 64}, 42, Timer('cpu'))
    assert not empty
    assert np.all(result == 123)
