

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
from .config import BACKBONES, load_config, require_paths, validate_config


def parser():
    p = argparse.ArgumentParser(
        prog="magicdrag", description="Multi-backbone MagicDrag for DragPaint"
    )
    subs = p.add_subparsers(dest="command", required=True)
    for name in ("doctor", "train", "infer", "evaluate", "run"):
        s = subs.add_parser(name)
        s.add_argument("--backbone", choices=BACKBONES, default="sd15")
        s.add_argument("--project", type=Path)
        s.add_argument("--config", type=Path)
        s.add_argument("--paths", type=Path)
        if name == "doctor":
            s.add_argument(
                "--checkpoints",
                action="store_true",
                help="Inspect configured checkpoints and report missing files",
            )
            s.add_argument(
                "--strict",
                action="store_true",
                help="Return failure if model/data paths or reference dependencies are missing",
            )
            continue
        s.add_argument(
            "--output",
            type=Path,
            required=True,
            help="Dedicated run directory, reused only to resume the same identity",
        )
        s.add_argument("--device", default="cuda:0")
        s.add_argument("--cpu-budget", type=int, default=6)
        s.add_argument("--threads", type=int, default=2)
        s.add_argument("--workers", type=int, default=2)
        s.add_argument("--prefetch", type=int, default=2)
        s.add_argument("--gpu-memory-fraction", type=float, default=0.9)
        if name in ("infer", "run"):
            s.add_argument("--checkpoint", type=Path)
            s.add_argument(
                "--limit",
                type=int,
                help="Explicit limited diagnostic dataset; recorded in manifest",
            )
            s.add_argument("--dtype", choices=("float16", "float32", "bfloat16"))
        if name in ("train", "run"):
            s.add_argument("--resume", action="store_true")
            s.add_argument(
                "--init-checkpoint",
                type=Path,
                help="Warm start a NEW run; not equivalent to resume",
            )
            s.add_argument("--epochs", type=int)
            s.add_argument("--batch-size", type=int)
            s.add_argument("--microbatch-size", type=int)
        if name == "run":
            s.add_argument(
                "--train",
                action="store_true",
                help="Train before inference and saved-image metrics",
            )
        if name in ("evaluate", "run"):
            s.add_argument(
                "--pixel-only",
                action="store_true",
                help="Explicitly omit LPIPS and MD; output is marked incomplete metric coverage",
            )
    return p


def doctor(cfg, checkpoints=False):
    packages = {}
    for name in (
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "peft",
        "numpy",
        "opencv-python",
        "lpips",
        "sentencepiece",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    paths = {
        key: bool(value) and Path(value).exists() for key, value in cfg["paths"].items()
    }
    output = dict(
        backbone=cfg["backbone"],
        packages=packages,
        paths=paths,
        checkpoint_exists=Path(cfg["checkpoint"]).is_file(),
        gpu_test_performed=False,
        reference_diffusers="0.35.2",
        paths_file=cfg["paths_file"],
    )
    if checkpoints:
        from .models.checkpoints import inspect_checkpoint
        from .runtime.resources import configure

        configure(threads=1, workers=1, prefetch=1, cpu_budget=2)
        root = Path(cfg["project"])
        configs = {
            name: load_config(name, project=root, paths=cfg["paths_file"])
            for name in BACKBONES
        }
        output["checkpoints"] = {
            name: inspect_checkpoint(
                info["checkpoint"],
                info["checkpoint_sha256"],
            )
            if Path(info["checkpoint"]).is_file()
            else {"path": info["checkpoint"], "exists": False}
            for name, info in configs.items()
        }
    return output


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        cfg = load_config(args.backbone, args.project, args.paths, args.config)
        if args.command == "doctor":
            report = doctor(cfg, args.checkpoints)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            needed = ["model", "train_data", "eval_data", "md_model", "alexnet"]
            if cfg["backbone"] == "sd15":
                needed += ["lcm_lora", "taesd"]
            if args.strict and (
                not all(report["paths"][k] for k in needed)
                or not report["checkpoint_exists"]
                or not all(report["packages"].values())
                or report["packages"]["diffusers"] != "0.35.2"
            ):
                return 2
            return 0
        if (
            args.command == "run"
            and not args.train
            and (args.resume or args.init_checkpoint)
        ):
            raise ValueError(
                "--resume and --init-checkpoint require --train; inference resumes automatically"
            )
        if args.command == "run" and args.train and args.checkpoint:
            raise ValueError(
                "Use --init-checkpoint for training; --checkpoint selects inference-only weights"
            )
        for name in ("epochs", "batch_size", "microbatch_size"):
            value = getattr(args, name, None)
            if value is not None:
                cfg["training"][name] = value
        if getattr(args, "dtype", None):
            cfg["inference_dtype"] = args.dtype
        validate_config(cfg)
        if not 0 < args.gpu_memory_fraction <= 1:
            raise ValueError("GPU memory fraction must be (0,1]")
        from .runtime.resources import configure

        resources = configure(
            args.threads, args.workers, args.prefetch, args.cpu_budget
        )
        resources["gpu_memory_fraction"] = args.gpu_memory_fraction
        import torch

        if args.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA unavailable; use doctor for CPU-only validation"
                )
            torch.cuda.set_device(torch.device(args.device))
            torch.cuda.set_per_process_memory_fraction(
                args.gpu_memory_fraction, args.device
            )
        if args.command in ("train", "run") and (args.command == "train" or args.train):
            from .training.runner import train

            require_paths(cfg, training=True)
            train_dir = (
                args.output if args.command == "train" else args.output / "training"
            )
            checkpoint = train(
                cfg,
                train_dir,
                args.device,
                resources,
                args.resume,
                args.init_checkpoint,
            )
        else:
            checkpoint = getattr(args, "checkpoint", None)
        if args.command in ("infer", "run"):
            from .inference import infer

            require_paths(cfg)
            infer_dir = (
                args.output if args.command == "infer" else args.output / "inference"
            )
            infer(cfg, infer_dir, args.device, resources, checkpoint, args.limit)
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        if args.command in ("evaluate", "run"):
            from .evaluation.runner import evaluate

            infer_dir = (
                args.output if args.command == "evaluate" else args.output / "inference"
            )
            evaluate(cfg, infer_dir, args.device, resources, args.pixel_only)
        return 0
    except (
        ValueError,
        RuntimeError,
        FileNotFoundError,
        FileExistsError,
        ImportError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
