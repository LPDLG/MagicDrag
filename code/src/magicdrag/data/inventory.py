

from pathlib import Path
import hashlib
import pickle
from time import perf_counter
import numpy as np
from PIL import Image
from ..runtime.io import sha256


def discover(root, require_target=True):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    entries = []
    for p in sorted(root.rglob("original_image.png")):
        folder = p.parent
        meta = folder / "meta_data_i4p.pkl"
        target = folder / "result.png"
        if not meta.is_file() or (require_target and not target.is_file()):
            raise ValueError(f"Incomplete DragPaint sample: {folder}")
        with meta.open("rb") as f:
            data = pickle.load(f)
        points = np.asarray(data["points"], dtype=np.float32).reshape(-1, 2)
        with Image.open(p) as im:
            width, height = im.size
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite control points: {meta}")
        mask = np.asarray(data["mask"])
        if mask.shape != (height, width) or not np.isfinite(mask).all():
            raise ValueError(f"Invalid mask: {meta}")
        if (
            (points < 0).any()
            or (points[:, 0] >= width).any()
            or (points[:, 1] >= height).any()
        ):
            raise ValueError(f"Point outside image: {meta}")
        sample_id = folder.relative_to(root).as_posix()
        if sample_id == ".":
            sample_id = folder.name
        entries.append(
            dict(
                id=sample_id,
                key=hashlib.sha256(sample_id.encode()).hexdigest()[:20],
                path=str(folder),
                points=len(points) // 2,
                metadata_note=(
                    "no_complete_control_point_pairs"
                    if len(points) < 2
                    else "ignored_trailing_unpaired_point"
                    if len(points) % 2
                    else ""
                ),
                hashes={q.name: sha256(q) for q in (p, meta, target) if q.exists()},
            )
        )
    if not entries:
        raise ValueError(f"No DragPaint samples under {root}")
    if len({r["key"] for r in entries}) != len(entries):
        raise ValueError("Sample key collision")
    return entries


def load_raw(entry):
    start = perf_counter()
    path = Path(entry["path"])

    image = np.array(Image.open(path / "original_image.png").convert("RGB"))
    with (path / "meta_data_i4p.pkl").open("rb") as f:
        meta = pickle.load(f)
    points = np.asarray(meta["points"], dtype=np.float32).reshape(-1, 2)
    return (
        entry,
        image,
        (np.asarray(meta["mask"]) > 0).astype(np.uint8),
        points[: len(points) // 2 * 2],
        perf_counter() - start,
    )


def load_preprocessed(request):
    entry, size, warp_order, seed = request
    start = perf_counter()
    from .dataset import DragPaintDataset

    dataset = DragPaintDataset(
        entry["path"],
        image_size=size,
        augment=False,
        sample_dirs=[Path(entry["path"])],
        metric_reference="auto",
        warp_order=warp_order,
        seed=seed,
    )
    dataset.max_points = max(16, entry["points"])
    return entry, dataset[0], perf_counter() - start
