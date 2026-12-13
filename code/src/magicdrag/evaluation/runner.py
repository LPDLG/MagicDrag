

from pathlib import Path
import numpy as np
from .regions import RegionMetrics
from ..runtime.io import (
    read_json,
    atomic_json,
    atomic_csv,
    digest,
    sha256,
    source_identity,
    model_identity,
    run_lock,
)
from ..runtime.resources import bounded_map
from ..data.inventory import discover, load_preprocessed
from ..inference import committed

METRICS = [
    "mse",
    "psnr",
    "ssim",
    "lpips",
    "md",
    "edit_l1",
    "edit_ssim",
    "boundary_l1",
    "boundary_gradient",
    "path_l1",
    "path_gradient",
    "outside_l1",
    "outside_psnr",
]


def pixel_metrics(pred, target, batch, device):
    metric = RegionMetrics()
    metric.device = device
    import torch.nn.functional as F

    if pred.shape[-2:] != target.shape[-2:]:
        pred = F.interpolate(
            pred, size=target.shape[-2:], mode="bilinear", align_corners=False
        )
    weights = metric._build_eval_metric_weights(batch, target.shape[-2:])
    diff = (pred - target).abs()
    mse = (pred - target).square().mean().item()
    result = dict(
        mse=mse,
        psnr=float(-10 * np.log10(max(mse, 1e-12))),
        ssim=metric._ssim(pred, target).item(),
        lpips=None,
        md=None,
    )
    for region, prefix in [
        ("edit", "edit"),
        ("boundary", "boundary"),
        ("path", "path"),
        ("outside", "outside"),
    ]:
        w = weights[region]
        extra = {
            "edit": "edit_ssim",
            "boundary": "boundary_gradient",
            "path": "path_gradient",
            "outside": "outside_psnr",
        }[region]
        result[prefix + "_l1"] = result[extra] = None
        if w.sum().item() <= 1e-6:
            continue
        result[prefix + "_l1"] = metric._masked_channel_mean(diff, w).item()
        if region == "edit":
            result[extra] = metric._masked_ssim(pred, target, w).item()
        elif region == "outside":
            result[extra] = float(
                -10
                * np.log10(
                    max(metric._masked_channel_mean(diff.square(), w).item(), 1e-12)
                )
            )
        else:
            result[extra] = metric._masked_gradient_l1_values(pred, target, w).item()
    return result, pred


def evaluate(cfg, run, device, resources, pixel_only=False):
    import torch
    from PIL import Image
    from torch.utils.data import default_collate

    run = Path(run).resolve()
    with run_lock(run):
        manifest = read_json(run / "manifest.json")
        complete = read_json(run / "complete.json")
        if manifest["identity"]["config"]["backbone"] != cfg["backbone"]:
            raise ValueError(
                "Evaluation backbone must match the completed inference run"
            )
        if not complete["complete"] or complete["run_id"] != manifest["run_id"]:
            raise ValueError("All predictions must be finished before metrics")
        entries = manifest["identity"]["samples"]
        current = {e["id"]: e for e in discover(cfg["paths"]["eval_data"])}
        if any(e != current.get(e["id"]) for e in entries):
            raise ValueError("Evaluation input changed after inference")
        images = {e["id"]: committed(run, e, manifest["run_id"]) for e in entries}
        if not all(images.values()):
            raise ValueError("Missing committed inference images")
        metrics = run / "metrics"
        metrics.mkdir(exist_ok=True)

        protocol = dict(
            run_id=manifest["run_id"],
            sources=source_identity(),
            pixel_only=pixel_only,
            evaluation_grid=512,
            reference="result.png",
            md_reference="original_image.png",
            md_protocol=dict(
                timestep=261, up_ft_index=1, ensemble_size=8, seed=42, dtype=cfg.get("evaluation_dtype", "float32")
            ),
            lpips_size=224,
            regions="fixed full-model 512 grid, resize before warp",
            units="raw, no x100 scaling",
        )
        if not pixel_only:
            for key in ("md_model", "alexnet"):
                if not cfg["paths"].get(key) or not Path(cfg["paths"][key]).exists():
                    raise FileNotFoundError(f"Missing metric weights: {key}")
            protocol["md_model"] = model_identity(cfg["paths"]["md_model"])
            protocol["alexnet_sha256"] = sha256(cfg["paths"]["alexnet"])
        identity = digest(protocol)
        if (metrics / "protocol.json").exists() and digest(
            read_json(metrics / "protocol.json")
        ) != identity:
            raise ValueError(
                "Metric protocol changed; use a separate inference/output directory"
            )
        atomic_json(metrics / "protocol.json", protocol)
        rows = {}
        pending = []
        for e in entries:
            path = metrics / "samples" / (e["key"] + ".json")
            if path.exists():
                r = read_json(path)
                if (
                    r["identity"] != identity
                    or r["prediction_sha256"] != images[e["id"]]["image_sha256"]
                ):
                    raise ValueError("Stale metric commit")

                if r["md_status"] != "error":
                    rows[e["id"]] = r
                    continue
            pending.append(e)
        lpips_model = md = None
        if pending and not pixel_only:
            import lpips
            from .md import DiftMeanDistanceComputer


            lpips_model = (
                lpips.LPIPS(net="alex", pnet_rand=True).to(device).float().eval()
            )
            alex = torch.load(
                cfg["paths"]["alexnet"], map_location="cpu", weights_only=True
            )

            mapping = [
                (lpips_model.net.slice1, [0, 1]),
                (lpips_model.net.slice2, [2, 3, 4]),
                (lpips_model.net.slice3, [5, 6, 7]),
                (lpips_model.net.slice4, [8, 9]),
                (lpips_model.net.slice5, [10, 11]),
            ]
            for module, indices in mapping:
                state = {
                    k.removeprefix("features."): v
                    for k, v in alex.items()
                    if k.startswith("features.") and int(k.split(".")[1]) in indices
                }
                module.load_state_dict(state, strict=True)
            md = DiftMeanDistanceComputer(
                cfg["paths"]["md_model"],
                device=device,
                dtype_name=cfg.get("evaluation_dtype", "float32"),
                timestep=261,
                up_ft_index=1,
                ensemble_size=8,
                seed=42,
            )
        requests = [(e, 512, "resize_then_warp", 42) for e in pending]
        with torch.no_grad():
            for entry, sample, _ in bounded_map(
                load_preprocessed,
                requests,
                resources["workers"],
                resources["workers"] * resources["prefetch"],
            ):
                batch = default_collate([sample])
                image = run / images[entry["id"]]["image"]
                pred = (
                    torch.from_numpy(np.array(Image.open(image).convert("RGB")))
                    .permute(2, 0, 1)[None]
                    .to(device)
                    .float()
                    / 255
                )
                target = batch["reference_image"].to(device).float()
                result, pred = pixel_metrics(pred, target, batch, device)
                result.update(
                    sample_id=entry["id"],
                    identity=identity,
                    prediction_sha256=images[entry["id"]]["image_sha256"],
                    md_status="disabled_explicitly" if pixel_only else "ok",
                    md_error="",
                    md_pair_count=0,
                    lpips_status="disabled_explicitly" if pixel_only else "ok",
                )
                if lpips_model is not None:
                    result["lpips"] = lpips_model(
                        RegionMetrics._prepare_lpips_input(pred),
                        RegionMetrics._prepare_lpips_input(target),
                    ).item()
                    try:
                        from .md import load_points_metadata, load_rgb_image

                        if entry.get("metadata_note"):
                            raise InvalidPointMetadata(
                                "MD requires complete point pairs; original metadata was not modified"
                            )
                        points, prompt, _ = load_points_metadata(
                            Path(entry["path"]) / "meta_data_i4p.pkl"
                        )
                        if len(points) < 2 or len(points) % 2:
                            raise InvalidPointMetadata(
                                "MD requires complete point pairs; original metadata was not modified"
                            )
                        value = md.compute(
                            load_rgb_image(Path(entry["path"]) / "original_image.png"),
                            load_rgb_image(image),
                            points,
                            prompt,
                        )
                        if not np.isfinite(value.md):
                            raise ValueError("Nonfinite MD")
                        result.update(md=value.md, md_pair_count=value.pair_count)
                    except InvalidPointMetadata as exc:
                        result.update(md_status="invalid_metadata", md_error=str(exc))
                    except Exception as exc:
                        result.update(
                            md_status="error", md_error=f"{type(exc).__name__}: {exc}"
                        )
                atomic_json(metrics / "samples" / (entry["key"] + ".json"), result)
                rows[entry["id"]] = result
                print("Metrics:", entry["id"], flush=True)
        ordered = [rows[e["id"]] for e in entries]
        atomic_csv(metrics / "per_sample.csv", ordered)
        summary = []
        for key in METRICS:
            values = [
                r[key] for r in ordered if r[key] is not None and np.isfinite(r[key])
            ]
            summary.append(
                dict(
                    metric=key,
                    n_pairs=len(entries),
                    n_valid=len(values),
                    n_missing=len(entries) - len(values),
                    mean=float(np.mean(values)) if values else None,
                    std=float(np.std(values)) if values else None,
                )
            )
        atomic_csv(metrics / "summary.csv", summary)
        failures = sum(r["md_status"] == "error" for r in ordered)
        atomic_json(
            metrics / "complete.json",
            dict(
                complete=failures == 0,
                pixel_only=pixel_only,
                n=len(entries),
                md_errors=failures,
            ),
        )
        if failures:
            raise RuntimeError(
                f"{failures} MD evaluations failed; rerun the same command to retry them"
            )
    return metrics


class InvalidPointMetadata(ValueError):
    pass
