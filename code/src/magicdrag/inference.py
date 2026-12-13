

from pathlib import Path
from time import perf_counter
from contextlib import closing
import gc
import os
import numpy as np
from PIL import Image
from .runtime.io import (
    atomic_json,
    atomic_csv,
    read_json,
    sha256,
    source_identity,
    backbone_identity,
    establish_run,
    run_lock,
)
from .runtime.resources import bounded_map, seed_all
from .runtime.timing import Timer, memory
from .data.inventory import discover, load_raw, load_preprocessed


def sample_seed(cfg, sample_id):
    import hashlib

    if cfg["backbone"] == "sd15":
        return (
            cfg["seed"] + int(hashlib.sha256(sample_id.encode()).hexdigest()[:8], 16)
        ) % 2**31
    return cfg[
        "seed"
    ]


def committed(run, entry, run_id):
    record = Path(run) / "samples" / (entry["key"] + ".json")
    if not record.exists():
        return None
    data = read_json(record)
    image = Path(run) / data["image"]
    if not image.resolve().is_relative_to(Path(run).resolve()):
        raise ValueError("Image outside run directory")
    if data["run_id"] != run_id or data["id"] != entry["id"]:
        raise ValueError("Sample commit belongs to a different run")
    if not image.exists() or sha256(image) != data["image_sha256"]:
        raise ValueError(f"Committed prediction missing/modified: {image}")
    return data


def commit_image(run, entry, array, run_id, stats):
    run = Path(run)
    target = run / "images" / entry["key"] / "dragged_image.png"
    target.parent.mkdir(parents=True, exist_ok=True)

    temp = target.with_suffix(".png.tmp")
    with temp.open("wb") as f:
        Image.fromarray(array).save(f, format="PNG")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, target)
    record = dict(
        run_id=run_id,
        id=entry["id"],
        image=target.relative_to(run).as_posix(),
        image_sha256=sha256(target),
        **stats,
    )
    atomic_json(run / "samples" / (entry["key"] + ".json"), record)
    return record


def native_edit(model, image, region, points, cfg, seed, timer):
    from .data.geometry import bi_warp

    with timer.scope("warp", synchronize=False):
        source, target, mask = bi_warp(region, points, cfg["kernel"])
        preview = image.copy()
        if len(source):
            preview[target[:, 1], target[:, 0]] = image[source[:, 1], source[:, 0]]
    if not mask.any():
        return preview, True
    with timer.scope("resize", synchronize=False):
        size = cfg["image_size"]
        input_image = np.array(Image.fromarray(preview).resize((size, size)))
        input_mask = np.array(
            Image.fromarray(mask.astype(np.uint8)).resize(
                (size, size), Image.Resampling.NEAREST
            )
        )
        scaled = points.copy()
        scaled[:, 0] *= size / image.shape[1]
        scaled[:, 1] *= size / image.shape[0]
    with timer.scope("edit"):
        result = model.generate(
            input_image, input_mask, scaled[::2], scaled[1::2], seed
        )
    with timer.scope("resize_output", synchronize=False):
        result = np.array(result.resize((image.shape[1], image.shape[0])))
    return result, False


def infer(cfg, output, device, resources, checkpoint=None, limit=None):
    import torch
    from torch.utils.data import default_collate
    from .models.factory import create_model, inference_parameter_count

    checkpoint = Path(checkpoint or cfg["checkpoint"])
    checkpoint_hash = sha256(checkpoint)
    if (
        checkpoint.resolve() == Path(cfg["checkpoint"]).resolve()
        and cfg.get("checkpoint_sha256")
        and checkpoint_hash != cfg["checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint differs from the configured SHA-256")
    entries = discover(cfg["paths"]["eval_data"], require_target=False)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        entries = entries[:limit]
    identity = dict(
        stage="inference",
        config=cfg,
        checkpoint_sha256=checkpoint_hash,
        model=backbone_identity(cfg),
        sources=source_identity(),
        samples=entries,
        limit=limit,
        device=str(device),
        resources=resources,
    )
    run = Path(output).resolve()
    with run_lock(run):
        manifest = establish_run(run, identity)
        run_id = manifest["run_id"]
        pending = [e for e in entries if committed(run, e, run_id) is None]
        if pending:
            seed_all(cfg["seed"])
            timer = Timer(device)
            with timer.scope("model_load"):
                model = create_model(
                    cfg, device, checkpoint=checkpoint, expected_sha256=checkpoint_hash
                )
            atomic_json(
                run / "startup.json",
                dict(
                    stages=timer.stages,
                    parameters_m=inference_parameter_count(model) / 1e6,
                    memory=memory(device),
                ),
            )
            if cfg["backbone"] == "sd15":
                function = load_preprocessed
                requests = [
                    (e, cfg["image_size"], cfg["warp_order"], cfg["seed"])
                    for e in pending
                ]
            else:
                function = load_raw
                requests = pending
            loaded = bounded_map(
                function,
                requests,
                resources["workers"],
                resources["workers"] * resources["prefetch"],
            )
            try:
                with closing(loaded):
                    for index in range(len(pending)):
                        start = perf_counter()
                        data = next(loaded)
                        wait = perf_counter() - start
                        entry = data[0]
                        seed = sample_seed(cfg, entry["id"])
                        seed_all(seed)
                        timer = Timer(device)
                        mem_start = memory(device, reset=True)
                        if cfg["backbone"] == "sd15":
                            _, sample, preparation = data
                            batch = default_collate([sample])
                            with timer.scope("host_to_device"):
                                for key in (
                                    "original_image",
                                    "reference_image",
                                    "warped_image",
                                    "inpaint_mask",
                                ):
                                    value = batch[key]
                                    if str(device).startswith("cuda"):
                                        value = value.pin_memory()
                                    batch[key] = value.to(
                                        device=device,
                                        dtype=model.dtype,
                                        non_blocking=True,
                                    )
                            empty = not bool(batch["inpaint_mask"].any())
                            with torch.inference_mode(), timer.scope("edit"):
                                pred = model._generate_eval_images(
                                    batch, cfg["steps"]
                                )
                            with timer.scope("to_cpu"):
                                if not torch.isfinite(pred).all():
                                    raise FloatingPointError(entry["id"])
                                array = (
                                    pred[0]
                                    .clamp(0, 1)
                                    .mul(255)
                                    .round()
                                    .byte()
                                    .permute(1, 2, 0)
                                    .cpu()
                                    .numpy()
                                )
                            timer.stages["cpu_preprocess_including_read"] = preparation
                        else:
                            _, image, region, points, read_time = data
                            with torch.inference_mode():
                                array, empty = native_edit(
                                    model, image, region, points, cfg, seed, timer
                                )
                            timer.stages["read"] = read_time
                        peak = memory(device)
                        stats = dict(
                            seed=seed,
                            empty_mask=empty,
                            stages=timer.stages,
                            data_wait_sec=wait,
                            memory_start=mem_start,
                            memory=peak,
                        )
                        with timer.scope("save", synchronize=False):
                            record = commit_image(run, entry, array, run_id, stats)

                        record["stages"] = dict(timer.stages)
                        atomic_json(run / "samples" / (entry["key"] + ".json"), record)
                        print(
                            f"Saved {entry['id']} ({index + 1}/{len(pending)} pending)",
                            flush=True,
                        )
            finally:
                model.unet_injector.retain_for_backward = False
                model.unet_injector.clear_active()
                model.unet_injector.remove_hooks()
                del model
                gc.collect()
        results = [committed(run, e, run_id) for e in entries]
        assert all(results)
        rows = [
            dict(
                sample=r["id"],
                seed=r["seed"],
                empty_mask=r["empty_mask"],
                edit_sec=r["stages"].get("edit", 0),
                read_sec=r["stages"].get("read", 0),
                cpu_preprocess_sec=r["stages"].get("cpu_preprocess_including_read", 0)
                + r["stages"].get("warp", 0)
                + r["stages"].get("resize", 0),
                host_to_device_sec=r["stages"].get("host_to_device", 0),
                resize_output_sec=r["stages"].get("resize_output", 0),
                save_sec=r["stages"].get("save", 0),
                data_wait_sec=r["data_wait_sec"],
                **r["memory"],
            )
            for r in results
        ]
        atomic_csv(run / "performance_samples.csv", rows)
        atomic_json(
            run / "complete.json",
            dict(
                complete=True, run_id=run_id, n=len(entries), limited=limit is not None
            ),
        )
    return run
