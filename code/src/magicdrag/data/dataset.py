from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import cv2
import torch

from pathlib import Path
import pickle, random, hashlib
from PIL import Image
from torch.utils.data import Dataset
from .geometry import bi_warp
from ..models.components import (
    compute_dense_deformation_field,
    compute_drag_soft_region_prior,
)

_BI_WARP_IMPORT_ERROR = None


def _copy_point_patches(
    image: np.ndarray,
    handle_points: np.ndarray,
    target_points: np.ndarray,
    radius: int = 5,
) -> np.ndarray:
    warped = image.copy()
    h, w = image.shape[:2]
    for source, target in zip(handle_points, target_points):
        sx, sy = np.round(source).astype(np.int32)
        tx, ty = np.round(target).astype(np.int32)
        sx0, sx1 = max(0, sx - radius), min(w, sx + radius + 1)
        sy0, sy1 = max(0, sy - radius), min(h, sy + radius + 1)
        tx0, tx1 = max(0, tx - radius), min(w, tx + radius + 1)
        ty0, ty1 = max(0, ty - radius), min(h, ty + radius + 1)
        patch = image[sy0:sy1, sx0:sx1]
        dst_h = min(patch.shape[0], ty1 - ty0)
        dst_w = min(patch.shape[1], tx1 - tx0)
        if dst_h > 0 and dst_w > 0:
            warped[ty0 : ty0 + dst_h, tx0 : tx0 + dst_w] = patch[:dst_h, :dst_w]
    return warped


def _warp_image_with_bi_warp(
    image: np.ndarray,
    region_mask: np.ndarray,
    control_points: np.ndarray,
    fallback_handle_points: np.ndarray,
    fallback_target_points: np.ndarray,
    sample_dir: Path,
    allow_point_patch_fallback: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if bi_warp is None:
        message = f"bi_warp is unavailable; formal ablation data construction cannot match train_enhanced.py: {_BI_WARP_IMPORT_ERROR}"
        if allow_point_patch_fallback:
            print(f"[Warning] {message}; using point-patch fallback for {sample_dir}")
            return _copy_point_patches(
                image, fallback_handle_points, fallback_target_points
            ), region_mask
        raise RuntimeError(message)

    try:
        warp_result = bi_warp(region_mask, control_points)
        handle_pts, target_pts, inpaint_mask = warp_result[:3]
        warped_image = image.copy()
        if len(handle_pts) > 0:
            handle_pts = np.rint(np.asarray(handle_pts)).astype(np.int32)
            target_pts = np.rint(np.asarray(target_pts)).astype(np.int32)
            height, width = image.shape[:2]
            valid = (
                (handle_pts[:, 0] >= 0)
                & (handle_pts[:, 0] < width)
                & (handle_pts[:, 1] >= 0)
                & (handle_pts[:, 1] < height)
                & (target_pts[:, 0] >= 0)
                & (target_pts[:, 0] < width)
                & (target_pts[:, 1] >= 0)
                & (target_pts[:, 1] < height)
            )
            handle_pts = handle_pts[valid]
            target_pts = target_pts[valid]
            if len(handle_pts) > 0:
                warped_image[target_pts[:, 1], target_pts[:, 0]] = image[
                    handle_pts[:, 1], handle_pts[:, 0]
                ]
        return warped_image, np.asarray(inpaint_mask, dtype=np.uint8)
    except Exception as exc:
        if allow_point_patch_fallback:
            print(
                f"[Warning] bi_warp failed for {sample_dir}; using point-patch fallback: {exc}"
            )
            return _copy_point_patches(
                image, fallback_handle_points, fallback_target_points
            ), region_mask
        raise RuntimeError(
            f"bi_warp failed for {sample_dir}; refusing an image-copy fallback"
        ) from exc


def _resize_rgb(image: np.ndarray, image_size: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(
            image, (image_size, image_size), interpolation=cv2.INTER_LINEAR
        )
    pil = Image.fromarray(image.astype(np.uint8), mode="RGB")
    return np.array(pil.resize((image_size, image_size), resample=Image.BILINEAR))


def _resize_mask(mask: np.ndarray, image_size: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(
            mask.astype(np.uint8),
            (image_size, image_size),
            interpolation=cv2.INTER_NEAREST,
        )
    pil = Image.fromarray(mask.astype(np.uint8))
    return np.array(pil.resize((image_size, image_size), resample=Image.NEAREST))


class DragPaintDataset(Dataset):
    max_points: int = 16

    def __init__(
        self,
        data_dir: str,
        image_size: int = 512,
        augment: bool = True,
        sample_dirs: Optional[Sequence[Path]] = None,
        allow_point_patch_fallback: bool = False,
        metric_reference: str = "result",
        warp_order: str = "resize_then_warp",
        seed: int = 42,
    ):
        self.warp_order = warp_order
        self.seed = seed
        self.data_dir = Path(data_dir)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.allow_point_patch_fallback = bool(allow_point_patch_fallback)
        self.metric_reference = self._normalize_metric_reference(metric_reference)
        if sample_dirs is None:
            self.sample_dirs = self._discover_samples(self.data_dir)
        else:
            self.sample_dirs = [Path(p) for p in sample_dirs]
        if not self.sample_dirs:
            raise ValueError(f"No samples found in {data_dir}")

    @staticmethod
    def _discover_samples(data_dir: Path) -> List[Path]:
        sample_dirs = []
        for image_path in sorted(data_dir.rglob("original_image.png")):
            sample_dir = image_path.parent
            if (sample_dir / "meta_data_i4p.pkl").exists():
                sample_dirs.append(sample_dir)
        return sample_dirs

    @staticmethod
    def _normalize_metric_reference(metric_reference: str) -> str:
        normalized = metric_reference.strip().lower()
        aliases = {
            "auto": "auto",
            "original": "original",
            "original_image": "original",
            "original_image.png": "original",
            "result": "result",
            "result_image": "result",
            "result.png": "result",
        }
        if normalized not in aliases:
            raise ValueError(
                "metric_reference must be one of: auto, original, original_image.png, result, result.png"
            )
        return aliases[normalized]

    def resolve_reference_image_path(self, sample_dir: Path) -> Path:
        original_path = sample_dir / "original_image.png"
        result_path = sample_dir / "result.png"
        if self.metric_reference == "original":
            return original_path
        if self.metric_reference == "result":
            if not result_path.exists():
                raise FileNotFoundError(
                    f"result.png is required by --metric_reference result but is missing: {sample_dir}"
                )
            return result_path
        if self.metric_reference == "auto" and result_path.exists():
            return result_path
        return original_path

    def __len__(self) -> int:
        return len(self.sample_dirs)

    def load_sample(self, sample_dir: Path) -> Dict[str, Any]:
        image = np.array(Image.open(sample_dir / "original_image.png").convert("RGB"))
        reference_path = self.resolve_reference_image_path(sample_dir)
        reference_image = np.array(Image.open(reference_path).convert("RGB"))
        with open(sample_dir / "meta_data_i4p.pkl", "rb") as handle:
            meta_i4p = pickle.load(handle)

        points = np.asarray(meta_i4p["points"], dtype=np.float32).reshape(-1, 2)
        region_mask = np.asarray(meta_i4p["mask"], dtype=np.uint8)
        handle_points = points[0:-1:2]
        target_points = points[1::2]
        return {
            "image": image,
            "reference_image": reference_image,
            "reference_path": str(reference_path),
            "region_mask": region_mask,
            "control_points": points,
            "handle_points": handle_points,
            "target_points": target_points,
        }

    def _get_item(self, idx: int) -> Dict[str, torch.Tensor]:
        sample_dir = self.sample_dirs[idx]
        data = self.load_sample(sample_dir)
        image = data["image"]
        reference_image = data["reference_image"]
        region_mask = data["region_mask"]
        control_points = data["control_points"]
        handle_points = data["handle_points"]
        target_points = data["target_points"]

        ori_h, ori_w = image.shape[:2]
        image = _resize_rgb(image, self.image_size)
        reference_image = _resize_rgb(reference_image, self.image_size)
        region_mask = _resize_mask(region_mask, self.image_size)

        scale_x = self.image_size / float(ori_w)
        scale_y = self.image_size / float(ori_h)
        control_points = np.asarray(control_points, dtype=np.float32).copy()
        if len(control_points) > 0:
            control_points[:, 0] *= scale_x
            control_points[:, 1] *= scale_y
        handle_points = np.asarray(handle_points, dtype=np.float32).copy()
        target_points = np.asarray(target_points, dtype=np.float32).copy()
        if len(handle_points) > 0:
            handle_points[:, 0] *= scale_x
            handle_points[:, 1] *= scale_y
            target_points[:, 0] *= scale_x
            target_points[:, 1] *= scale_y

        warped_image, inpaint_mask = self._warp(
            image,
            region_mask,
            control_points,
            handle_points,
            target_points,
            sample_dir,
            allow_point_patch_fallback=self.allow_point_patch_fallback,
            raw=data,
        )
        if (
            compute_dense_deformation_field is None
            or compute_drag_soft_region_prior is None
        ):
            raise RuntimeError("MagicDrag conditioning modules are unavailable")

        deformation_field = compute_dense_deformation_field(
            handle_points,
            target_points,
            (self.image_size, self.image_size),
        )

        drag_prior = compute_drag_soft_region_prior(
            handle_points,
            target_points,
            inpaint_mask,
            (self.image_size, self.image_size),
        )
        soft_region_prior = drag_prior.soft_region.squeeze(0).squeeze(0).cpu().numpy()
        path_prior = drag_prior.path_heatmap.squeeze(0).squeeze(0).cpu().numpy()
        soft_boundary_prior = (
            drag_prior.soft_boundary.squeeze(0).squeeze(0).cpu().numpy()
        )

        if self.augment and random.random() > 0.5:
            image = np.fliplr(image).copy()
            reference_image = np.fliplr(reference_image).copy()
            warped_image = np.fliplr(warped_image).copy()
            inpaint_mask = np.fliplr(inpaint_mask).copy()
            deformation_field = np.fliplr(deformation_field).copy()
            deformation_field[..., 0] *= -1.0
            soft_region_prior = np.fliplr(soft_region_prior).copy()
            path_prior = np.fliplr(path_prior).copy()
            soft_boundary_prior = np.fliplr(soft_boundary_prior).copy()
            if len(handle_points) > 0:
                handle_points[:, 0] = self.image_size - 1 - handle_points[:, 0]
                target_points[:, 0] = self.image_size - 1 - target_points[:, 0]

        num_points = min(len(handle_points), self.max_points)
        handle_points_padded = np.zeros((self.max_points, 2), dtype=np.float32)
        target_points_padded = np.zeros((self.max_points, 2), dtype=np.float32)
        if num_points > 0:
            handle_points_padded[:num_points] = handle_points[:num_points]
            target_points_padded[:num_points] = target_points[:num_points]

        return {
            "sample_path": str(sample_dir),
            "reference_path": data["reference_path"],
            "original_image": torch.from_numpy(image).permute(2, 0, 1).float() / 255.0,
            "reference_image": torch.from_numpy(reference_image)
            .permute(2, 0, 1)
            .float()
            / 255.0,
            "warped_image": torch.from_numpy(warped_image).permute(2, 0, 1).float()
            / 255.0,
            "inpaint_mask": torch.from_numpy(
                np.asarray(inpaint_mask, dtype=np.float32)
            ),
            "deformation_field": torch.from_numpy(deformation_field)
            .permute(2, 0, 1)
            .float(),
            "soft_region_prior": torch.from_numpy(
                np.asarray(soft_region_prior, dtype=np.float32)
            ),
            "path_prior": torch.from_numpy(np.asarray(path_prior, dtype=np.float32)),
            "soft_boundary_prior": torch.from_numpy(
                np.asarray(soft_boundary_prior, dtype=np.float32)
            ),
            "handle_points": torch.from_numpy(handle_points_padded),
            "target_points": torch.from_numpy(target_points_padded),
            "point_count": torch.tensor(num_points, dtype=torch.long),
        }

    def _warp(
        self,
        image,
        region_mask,
        control_points,
        handles,
        targets,
        sample_dir,
        allow_point_patch_fallback=False,
        raw=None,
    ):
        if self.warp_order == "resize_then_warp":
            return _warp_image_with_bi_warp(
                image,
                region_mask,
                control_points,
                handles,
                targets,
                sample_dir,
                allow_point_patch_fallback,
            )
        if self.warp_order != "warp_then_resize":
            raise ValueError(f"Unknown warp order: {self.warp_order}")
        data = raw if raw is not None else self.load_sample(Path(sample_dir))
        preview, mask = _warp_image_with_bi_warp(
            data["image"],
            data["region_mask"],
            data["control_points"],
            data["handle_points"],
            data["target_points"],
            sample_dir,
            False,
        )
        size = (self.image_size, self.image_size)
        return np.array(Image.fromarray(preview).resize(size)), np.array(
            Image.fromarray(mask.astype(np.uint8)).resize(
                size, Image.Resampling.NEAREST
            )
        )

    def __getitem__(self, key):
        epoch, index = key if isinstance(key, tuple) else (0, key)

        seed = int.from_bytes(
            hashlib.sha256(f"{self.seed}:{epoch}:{index}".encode()).digest()[:4], "big"
        )
        state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            result = self._get_item(index)
            result["index"] = index
            return result
        finally:
            random.setstate(state[0])
            np.random.set_state(state[1])
            torch.set_rng_state(state[2])
