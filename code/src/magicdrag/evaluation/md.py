from __future__ import annotations
import math, pickle
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image

DEFAULT_TIMESTEP = 261
DEFAULT_UP_FT_INDEX = 1
DEFAULT_ENSEMBLE_SIZE = 8
DEFAULT_SEED = 42
DEFAULT_FEATURE_INPUT_SIZE = 768
DEFAULT_MODEL_PATH = ""


@dataclass
class PointPairResult:
    index: int
    handle_point_xy: List[float]
    target_point_xy: List[float]
    matched_point_xy: List[int]
    distance_normalized: float
    distance_px: float


@dataclass
class MeanDistanceResult:
    md: float
    pair_count: int
    image_size_wh: List[int]
    model_path: str
    timestep: int
    up_ft_index: int
    ensemble_size: int
    seed: int
    prompt: str
    pairs: List[PointPairResult]


def normalize_points(points: Any) -> List[List[float]]:
    if points is None:
        raise ValueError("pkl 中缺少 `points` 字段")
    points_array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points_array) < 2 or len(points_array) % 2 != 0:
        raise ValueError(
            f"`points` 数量必须为偶数且不少于 2，当前为 {len(points_array)}"
        )
    return [[float(point[0]), float(point[1])] for point in points_array]


def split_drag_points(
    points: Sequence[Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray]:
    points_array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    pair_count = len(points_array) // 2
    handle_points = points_array[0 : pair_count * 2 : 2]
    target_points = points_array[1 : pair_count * 2 : 2]
    return handle_points, target_points


def load_points_metadata(
    pkl_path: Path,
) -> Tuple[List[List[float]], str, Dict[str, Any]]:
    with pkl_path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"pkl 顶层对象必须是 dict，当前为 {type(payload).__name__}")
    if "points" not in payload:
        raise ValueError("pkl 顶层 dict 中没有 `points` 字段")
    points = normalize_points(payload["points"])
    prompt = payload.get("prompt") or ""
    return points, str(prompt), payload


def load_rgb_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def validate_existing_file(path_text: str, label: str) -> Path:
    path = Path(path_text.strip().strip('"'))
    if not path.exists():
        raise FileNotFoundError(f"{label} 不存在: {path}")
    if not path.is_file():
        raise ValueError(f"{label} 不是文件: {path}")
    return path.resolve()


def normalize_model_path_text(model_path: str) -> str:
    return model_path.strip().strip('"')


def is_local_model_path(model_path: str) -> bool:
    path = Path(normalize_model_path_text(model_path))
    return path.exists() and path.is_dir()


def validate_model_path(model_path: str) -> None:
    if not is_local_model_path(model_path):
        return
    path = Path(normalize_model_path_text(model_path))
    required = [
        "model_index.json",
        "unet",
        "vae",
        "scheduler",
        "text_encoder",
        "tokenizer",
    ]
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"本地模型目录缺少必要文件/子目录: {', '.join(missing)}"
        )


def seed_everything(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DiftMeanDistanceComputer:
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        device: str = "cuda",
        dtype_name: str = "auto",
        timestep: int = DEFAULT_TIMESTEP,
        up_ft_index: int = DEFAULT_UP_FT_INDEX,
        ensemble_size: int = DEFAULT_ENSEMBLE_SIZE,
        seed: int = DEFAULT_SEED,
        progress: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.model_path = normalize_model_path_text(model_path)
        self.device_name = device
        self.dtype_name = dtype_name
        self.timestep = int(timestep)
        self.up_ft_index = int(up_ft_index)
        self.ensemble_size = int(ensemble_size)
        self.seed = int(seed)
        self.progress = progress or (lambda _message: None)
        self.loaded = False

    def load(self) -> None:
        if self.loaded:
            return
        import torch
        import torch.nn.functional as functional
        from diffusers import StableDiffusionPipeline

        if self.device_name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "DIFT/MD 计算需要 CUDA；当前 torch.cuda.is_available() 为 False"
            )

        validate_model_path(self.model_path)
        local_files_only = is_local_model_path(self.model_path)
        self.progress(f"加载 SD1.5/DIFT 模型: {self.model_path}")
        if local_files_only:
            self.progress(
                "检测到本地模型目录，使用 local_files_only=True，禁止联网查找"
            )
        self.torch = torch
        self.functional = functional
        if self.dtype_name == "float16" or (
            self.dtype_name == "auto" and self.device_name.startswith("cuda")
        ):
            self.dtype = torch.float16
        elif self.dtype_name == "bfloat16":
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float32

        self.progress(
            "加载 StableDiffusionPipeline 组件（UNet/VAE/Text Encoder/Tokenizer）"
        )
        pipe = StableDiffusionPipeline.from_pretrained(
            self.model_path,
            safety_checker=None,
            torch_dtype=self.dtype,
            local_files_only=local_files_only,
        )
        self.progress(f"使用模型自带 Scheduler: {type(pipe.scheduler).__name__}")
        self.progress(f"移动 Pipeline 到 {self.device_name}")
        pipe = pipe.to(self.device_name)
        self.progress("启用 attention slicing，并释放 VAE decoder")
        pipe.enable_attention_slicing()
        pipe.vae.decoder = None
        self.pipe = pipe
        self.loaded = True
        self.progress("模型加载完成")

    def _encode_prompt(self, prompt: str) -> Any:
        pipe = self.pipe
        if hasattr(pipe, "encode_prompt"):
            encoded = pipe.encode_prompt(
                prompt=prompt or "",
                device=self.device_name,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            prompt_embeds = (
                encoded[0] if isinstance(encoded, (tuple, list)) else encoded
            )
        else:
            prompt_embeds = pipe._encode_prompt(
                prompt=prompt or "",
                device=self.device_name,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
        return prompt_embeds.expand(self.ensemble_size, -1, -1)

    def image_to_tensor(self, image: np.ndarray) -> Any:
        torch = self.torch
        image_float = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(image_float).unsqueeze(0).permute(0, 3, 1, 2)
        return tensor.to(self.device_name, dtype=self.dtype)

    def extract_features(self, image: np.ndarray, prompt: str, label: str) -> Any:
        self.load()
        torch = self.torch
        pipe = self.pipe
        captured: List[Any] = []

        if self.up_ft_index < 0 or self.up_ft_index >= len(pipe.unet.up_blocks):
            raise ValueError(
                f"up_ft_index 越界: {self.up_ft_index}; 可用范围 0-{len(pipe.unet.up_blocks) - 1}"
            )

        def capture_feature(_module: Any, _inputs: Any, output: Any) -> None:
            feature = output[0] if isinstance(output, (tuple, list)) else output
            captured.append(feature.detach())

        self.progress(f"提取 {label} 的 DIFT 特征")
        image_tensor = self.image_to_tensor(image)
        image_tensor = self.functional.interpolate(
            image_tensor,
            size=(DEFAULT_FEATURE_INPUT_SIZE, DEFAULT_FEATURE_INPUT_SIZE),
        )
        prompt_embeds = self._encode_prompt(prompt)
        with torch.no_grad():
            latents = (
                pipe.vae.encode(image_tensor).latent_dist.mode()
                * pipe.vae.config.scaling_factor
            )
            latents = latents.expand(self.ensemble_size, -1, -1, -1)
            timestep = torch.tensor(
                self.timestep, dtype=torch.long, device=self.device_name
            )
            noise = torch.randn_like(latents)
            latents_noisy = pipe.scheduler.add_noise(latents, noise, timestep)
            hook = pipe.unet.up_blocks[self.up_ft_index].register_forward_hook(
                capture_feature
            )
            try:
                pipe.unet(latents_noisy, timestep, encoder_hidden_states=prompt_embeds)
            finally:
                hook.remove()

        if not captured:
            raise RuntimeError(f"DIFT 没有捕获到 up block {self.up_ft_index} 的特征")
        feature = captured[-1].mean(0, keepdim=True).float()
        del image_tensor, prompt_embeds, latents, noise, latents_noisy
        captured.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return feature

    def _create_search_mask(
        self, handle_points: Any, target_points: Any, image_size: Tuple[int, int]
    ) -> Any:
        torch = self.torch
        handle_points = handle_points.float()
        target_points = target_points.float()
        height, width = image_size
        search_radius = (
            (handle_points - target_points).norm(dim=1) / math.sqrt(2.0)
        ).clamp(min=5.0)

        y_grid, x_grid = torch.meshgrid(
            torch.arange(height, device=handle_points.device),
            torch.arange(width, device=handle_points.device),
            indexing="ij",
        )
        y_grid = y_grid.expand(len(handle_points), -1, -1)
        x_grid = x_grid.expand(len(handle_points), -1, -1)
        handle_distance = (
            (x_grid - handle_points[:, None, None, 0]) ** 2
            + (y_grid - handle_points[:, None, None, 1]) ** 2
        ).sqrt()
        target_distance = (
            (x_grid - target_points[:, None, None, 0]) ** 2
            + (y_grid - target_points[:, None, None, 1]) ** 2
        ).sqrt()
        return (handle_distance < search_radius[:, None, None]) | (
            target_distance < search_radius[:, None, None]
        )

    def _nearest_neighbor_matches(
        self,
        source_features: Any,
        result_features: Any,
        query_points: Any,
        search_mask: Any,
    ) -> Any:
        torch = self.torch
        functional = self.functional
        _, channels, height, width = source_features.shape
        query_points = query_points.long()
        source_vectors = source_features[
            0,
            :,
            query_points[:, 1],
            query_points[:, 0],
        ]
        source_vectors = functional.normalize(source_vectors, p=2, dim=0)
        result_vectors = functional.normalize(result_features, p=2, dim=1).view(
            channels, -1
        )
        similarity = torch.mm(source_vectors.t(), result_vectors)
        similarity = torch.where(
            search_mask.view(-1, height * width),
            similarity,
            torch.full_like(similarity, -torch.inf),
        )
        best_indices = similarity.argmax(dim=-1)
        matched_y = best_indices // width
        matched_x = best_indices % width
        return torch.stack((matched_x, matched_y), dim=1).float()

    def compute(
        self,
        original_image: np.ndarray,
        result_image: np.ndarray,
        points: Sequence[Sequence[float]],
        prompt: str,
    ) -> MeanDistanceResult:
        handle_points, target_points = split_drag_points(points)
        if len(handle_points) == 0 or len(target_points) == 0:
            raise ValueError("没有可计算的点对")

        self.load()
        torch = self.torch
        height, width = original_image.shape[:2]
        result_height, result_width = result_image.shape[:2]
        handle_points_tensor = torch.tensor(
            handle_points, device=self.device_name, dtype=torch.long
        )
        target_points_tensor = torch.tensor(
            target_points, device=self.device_name, dtype=torch.long
        )
        if result_image.shape[:2] != (height, width):
            self.progress(
                f"result image 尺寸 {result_width}x{result_height} 与 original 不一致，"
                "按参考实现 resize 到 original 尺寸并换算 target 坐标"
            )
            result_image = np.asarray(
                Image.fromarray(result_image).resize((width, height), Image.BILINEAR)
            )
            target_points_tensor = (
                target_points_tensor.float()
                * torch.tensor([width, height], device=self.device_name)
                / torch.tensor([result_width, result_height], device=self.device_name)
            ).long()

        handle_points_tensor[:, 0].clamp_(0, width - 1)
        handle_points_tensor[:, 1].clamp_(0, height - 1)
        target_points_tensor[:, 0].clamp_(0, width - 1)
        target_points_tensor[:, 1].clamp_(0, height - 1)

        seed_everything(self.seed)
        source_features = self.extract_features(
            original_image, prompt, "original image"
        )
        dragged_features = self.extract_features(result_image, prompt, "result image")
        functional = self.functional
        source_features = functional.interpolate(source_features, size=(height, width))
        dragged_features = functional.interpolate(
            dragged_features, size=(height, width)
        )

        self.progress("按 handle/target 邻域掩码进行特征匹配并计算归一化 MD")
        search_mask = self._create_search_mask(
            handle_points_tensor,
            target_points_tensor,
            (height, width),
        )
        matched_points = self._nearest_neighbor_matches(
            source_features,
            dragged_features,
            handle_points_tensor,
            search_mask,
        )
        displacement = target_points_tensor.float() - matched_points
        pair_distances_px = displacement.norm(dim=-1)
        pair_distances_normalized = (
            displacement
            / torch.tensor(
                [width, height], device=self.device_name, dtype=displacement.dtype
            )
        ).norm(dim=-1)

        pair_results: List[PointPairResult] = []
        for pair_index in range(len(handle_points_tensor)):
            matched_x = int(matched_points[pair_index, 0].detach().cpu().item())
            matched_y = int(matched_points[pair_index, 1].detach().cpu().item())
            pair_results.append(
                PointPairResult(
                    index=pair_index + 1,
                    handle_point_xy=[
                        float(
                            handle_points_tensor[pair_index, 0].detach().cpu().item()
                        ),
                        float(
                            handle_points_tensor[pair_index, 1].detach().cpu().item()
                        ),
                    ],
                    target_point_xy=[
                        float(
                            target_points_tensor[pair_index, 0].detach().cpu().item()
                        ),
                        float(
                            target_points_tensor[pair_index, 1].detach().cpu().item()
                        ),
                    ],
                    matched_point_xy=[int(matched_x), int(matched_y)],
                    distance_normalized=float(
                        pair_distances_normalized[pair_index].detach().cpu().item()
                    ),
                    distance_px=float(
                        pair_distances_px[pair_index].detach().cpu().item()
                    ),
                )
            )

        md = float(pair_distances_normalized.mean().detach().cpu().item())
        del (
            source_features,
            dragged_features,
            search_mask,
            matched_points,
            displacement,
            pair_distances_px,
            pair_distances_normalized,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return MeanDistanceResult(
            md=md,
            pair_count=len(pair_results),
            image_size_wh=[int(width), int(height)],
            model_path=self.model_path,
            timestep=self.timestep,
            up_ft_index=self.up_ft_index,
            ensemble_size=self.ensemble_size,
            seed=self.seed,
            prompt=prompt or "",
            pairs=pair_results,
        )
