import pickle
import random
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from magicdrag.data.dataset import DragPaintDataset
from magicdrag.data.inventory import discover, load_preprocessed, load_raw
from magicdrag.runtime.resources import bounded_map, worker_init
from magicdrag.training.state import EpochSampler


@pytest.mark.parametrize("order", ["resize_then_warp", "warp_then_resize"])
def test_dataset_prefetch_preserves_values_and_order(painting, order):
    entries = discover(painting)
    requests = [(e, 64, order, 42) for e in entries]
    serial = [load_preprocessed(r) for r in requests]
    parallel = list(bounded_map(load_preprocessed, requests, workers=2, capacity=2))
    for a, b in zip(serial, parallel):
        assert a[0] == b[0]
        for key, value in a[1].items():
            if torch.is_tensor(value):
                assert torch.equal(value, b[1][key]), key
            else:
                assert value == b[1][key]


def test_augmentation_is_epoch_index_deterministic_and_rng_isolated(painting):
    dataset = DragPaintDataset(painting, 64, augment=True)
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    direct = [dataset[(3, i)] for i in range(2)]
    assert before[0] == random.getstate()
    assert np.array_equal(before[1][1], np.random.get_state()[1])
    assert torch.equal(before[2], torch.get_rng_state())
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=[(3, 0), (3, 1)],
        num_workers=2,
        multiprocessing_context="spawn",
        worker_init_fn=worker_init,
    )
    for a, b in zip(direct, loader):
        assert torch.equal(a["warped_image"], b["warped_image"][0])
        assert torch.equal(a["handle_points"], b["handle_points"][0])


def test_historical_odd_point_policy_recorded(painting):
    path = painting / "case_0/meta_data_i4p.pkl"
    value = pickle.loads(path.read_bytes())
    value["points"].append([10, 10])
    path.write_bytes(pickle.dumps(value))
    entry = discover(painting)[0]
    assert entry["points"] == 1
    assert entry["metadata_note"] == "ignored_trailing_unpaired_point"
    assert load_raw(entry)[3].shape == (2, 2)
    assert load_preprocessed((entry, 64, "resize_then_warp", 42))[1]["point_count"] == 1


def test_input_changes_detectable_and_invalid_masks_rejected(painting):
    original = discover(painting)
    path = painting / "case_0/meta_data_i4p.pkl"
    value = pickle.loads(path.read_bytes())
    value["points"][1][0] += 1
    path.write_bytes(pickle.dumps(value))
    assert discover(painting)[0]["hashes"] != original[0]["hashes"]
    value["mask"] = np.zeros((1, 1))
    path.write_bytes(pickle.dumps(value))
    with pytest.raises(ValueError, match="mask"):
        discover(painting)


def test_unpaired_inference_does_not_require_target(painting):
    (painting / "case_0/result.png").unlink()
    entry = discover(painting, require_target=False)[0]
    sample = load_preprocessed((entry, 64, "resize_then_warp", 42))[1]
    assert torch.equal(sample["original_image"], sample["reference_image"])
    with pytest.raises(ValueError, match="Incomplete"):
        discover(painting)


def test_sampler_resume_is_suffix():
    whole = list(EpochSampler(17, 42, 3))
    assert list(EpochSampler(17, 42, 3, 6)) == whole[6:]
    assert sorted(i for _, i in whole) == list(range(17))
