

from copy import deepcopy
import json
import os
from pathlib import Path

BACKBONES = ("sd15", "sd2", "sdxl", "flux_fill")


def project_root(value=None):
    root = Path(
        value
        or os.environ.get("MAGICDRAG_PROJECT", Path(__file__).resolve().parents[2])
    ).resolve()
    if not (root / "configs").is_dir():
        raise ValueError(f"No MagicDrag configs directory in {root}; supply --project")
    return root


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_config(backbone, project=None, paths=None, config=None):
    root = project_root(project)
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone: {backbone}")
    cfg = deepcopy(read_json(config or root / "configs" / f"{backbone}.json"))
    if cfg["backbone"] != backbone:
        raise ValueError("--backbone and config disagree")
    pathfile = Path(paths).resolve() if paths else root / "paths.local.json"
    if paths and not pathfile.exists():
        raise FileNotFoundError(pathfile)
    if not pathfile.exists():
        pathfile = root / "paths.example.json"
    locations = read_json(pathfile)
    base = pathfile.parent

    def resolve(value):
        if not value:
            return ""
        value = os.path.expanduser(os.path.expandvars(str(value)))
        p = Path(value)
        return str((p if p.is_absolute() else base / p).resolve())

    cfg["paths"] = {
        key: resolve(locations.get(key))
        for key in (
            "train_data",
            "eval_data",
            "md_model",
            "alexnet",
            "lcm_lora",
            "taesd",
        )
    }
    cfg["paths"]["model"] = resolve(locations.get("base_models", {}).get(backbone))
    checkpoint = locations.get("checkpoints", {}).get(backbone)
    cfg["checkpoint"] = resolve(checkpoint) if checkpoint else str((root / cfg["checkpoint"]).resolve())
    cfg["project"] = str(root)
    cfg["paths_file"] = str(pathfile)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    if cfg["steps"] <= 0 or cfg["image_size"] % 64 or cfg["image_size"] < 64:
        raise ValueError("Positive steps and image_size divisible by 64 required")
    if cfg["inference_dtype"] not in ("float16", "float32", "bfloat16"):
        raise ValueError("Invalid inference dtype")
    train = cfg["training"]
    if train.get("dtype", "float32") != "float32":
        raise ValueError("Training requires float32 precision")
    if cfg.get("evaluation_dtype", "float32") != "float32":
        raise ValueError("Evaluation requires float32 precision")
    if cfg["inference_dtype"] == "float32" and cfg.get("variant") in ("fp16", "bf16"):
        raise ValueError("FP32 configuration must use the full-precision weight variant")
    if min(train["epochs"], train["batch_size"], train["microbatch_size"]) < 1:
        raise ValueError("Invalid training budget")
    if train["batch_size"] % train["microbatch_size"]:
        raise ValueError("batch_size must be divisible by microbatch_size")
    if cfg["backbone"] != "sd15" and cfg.get("lcm", False):
        raise ValueError("Native backbones do not use SD1.5 LCM-LoRA or TAESD")
    if cfg["warp_order"] not in ("resize_then_warp", "warp_then_resize"):
        raise ValueError("Invalid preprocessing protocol")


def require_paths(cfg, training=False, metrics=False):
    keys = ["model", "train_data" if training else "eval_data"]
    if cfg["backbone"] == "sd15":
        keys += ["lcm_lora", "taesd"]
    if metrics:
        keys += ["md_model", "alexnet"]
    missing = [
        key
        for key in keys
        if not cfg["paths"].get(key) or not Path(cfg["paths"][key]).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Configure existing local paths in {cfg['paths_file']}: {', '.join(missing)}"
        )
