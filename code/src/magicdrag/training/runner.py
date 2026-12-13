

from pathlib import Path
import gc
import os
import torch
from torch.utils.data import DataLoader
from .state import EpochSampler, capture_rng, restore_rng, require_resume
from ..data.dataset import DragPaintDataset
from ..data.inventory import discover
from ..models.factory import create_model, parameters
from ..models.checkpoints import load_modules, save_adapter
from ..runtime.resources import seed_all, worker_init
from ..runtime.io import (
    run_lock,
    establish_run,
    sha256,
    source_identity,
    backbone_identity,
    atomic_json,
    atomic_csv,
    read_json,
)
from ..runtime.timing import Timer, memory


def train(cfg, output, device, resources, resume=False, init_checkpoint=None):
    if resume and init_checkpoint:
        raise ValueError("Use either --resume or --init-checkpoint")
    budget = cfg["training"]
    batch_size = budget["batch_size"]
    micro = budget["microbatch_size"]
    entries = discover(cfg["paths"]["train_data"])
    updates = len(entries) // batch_size
    if updates == 0:
        raise ValueError("Training set smaller than effective batch size")
    identity = dict(
        stage="training",
        config=cfg,
        resources=resources,
        device=str(device),
        samples=entries,
        sources=source_identity(),
        model=backbone_identity(cfg),
        init_checkpoint_sha256=sha256(init_checkpoint) if init_checkpoint else None,
    )
    run = Path(output).resolve()
    with run_lock(run):
        if (run / "manifest.json").exists() and not resume:
            raise FileExistsError(
                "Training run exists. Use --resume or choose a new --output."
            )

        if resume:
            if not (run / "manifest.json").exists():
                raise FileNotFoundError("No training manifest to resume")
            previous = read_json(run / "manifest.json")
            identity["init_checkpoint_sha256"] = previous["identity"][
                "init_checkpoint_sha256"
            ]
        manifest = establish_run(run, identity)
        run_id = manifest["run_id"]
        seed_all(cfg["seed"])
        native = cfg["backbone"] != "sd15"
        model = create_model(cfg, device, training=True)
        if native:
            from ..models.native import NativeTrainingObjective

            objective = NativeTrainingObjective(model)
        else:
            objective = model
        if init_checkpoint:
            load_modules(model, init_checkpoint, cfg["backbone"])
        params = parameters(model)
        optimizer = torch.optim.AdamW(params, lr=3e-5, weight_decay=0.01, eps=1e-8)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=updates * budget["epochs"], eta_min=1e-6
        )
        dataset = DragPaintDataset(
            cfg["paths"]["train_data"],
            cfg["image_size"],
            True,
            [Path(e["path"]) for e in entries],
            metric_reference="result",
            warp_order=cfg["warp_order"],
            seed=cfg["seed"],
        )
        dataset.max_points = max(16, max(e["points"] for e in entries))
        state = dict(
            epoch=0,
            offset=0,
            global_step=0,
            best=float("inf"),
            loss_sum=0.0,
            loss_count=0,
        )
        resume_rng = None
        if resume:
            path = run / "checkpoints/last.pt"
            restored = load_modules(model, path, cfg["backbone"])
            info = require_resume(restored, run_id)
            optimizer.load_state_dict(info["optimizer"])
            scheduler.load_state_dict(info["scheduler"])
            state = {k: info[k] for k in state}
            resume_rng = info["rng"]
        if state["epoch"] >= budget["epochs"]:
            atomic_json(
                run / "complete.json",
                dict(
                    complete=True,
                    global_step=state["global_step"],
                    epochs=state["epoch"],
                ),
            )
            model.unet_injector.remove_hooks()
            objective = model = None
            gc.collect()
            return run / "checkpoints/best.pt"
        sampler = EpochSampler(
            len(dataset), cfg["seed"], state["epoch"], state["offset"]
        )
        loader = DataLoader(
            dataset,
            batch_size=micro,
            sampler=sampler,
            drop_last=True,
            num_workers=resources["workers"],
            prefetch_factor=resources["prefetch"],
            persistent_workers=True,
            pin_memory=str(device).startswith("cuda"),
            multiprocessing_context="spawn",
            worker_init_fn=worker_init,
            generator=torch.Generator().manual_seed(cfg["seed"]),
        )

        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = "1"
        if resume_rng is not None:
            restore_rng(resume_rng)
        atomic_json(
            run / "training_protocol.json",
            dict(
                effective_batch=batch_size,
                microbatch=micro,
                drop_last=True,
                updates_per_epoch=updates,
                epochs=budget["epochs"],
                backbone=cfg["backbone"],
                precision="FP32",
                timestep_sampling="one random diffusion/flow training timestep per input; not a full inference loop",
                inference_steps=cfg["steps"],
                loss="manuscript composite-target grouped MagicDrag loss",
                resume="optimizer-step boundary",
            ),
        )

        def save(name):
            info = dict(
                state,
                run_id=run_id,
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                rng=capture_rng(),
            )
            save_adapter(run / "checkpoints" / name, model, cfg, training_state=info)

        try:
            epoch_start = state["epoch"]
            for epoch in range(epoch_start, budget["epochs"]):
                sampler.epoch = epoch
                sampler.offset = state["offset"]
                iterator = iter(loader)
                remaining = updates - state["offset"] // batch_size
                for _ in range(remaining):
                    timer = Timer(device)
                    memory(device, reset=True)
                    optimizer.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    for _micro in range(batch_size // micro):
                        with timer.scope("data_wait", synchronize=False):
                            batch = next(iterator)
                        with timer.scope("host_to_device"):
                            for key, value in batch.items():
                                if isinstance(value, torch.Tensor) and key not in (
                                    "handle_points",
                                    "target_points",
                                    "point_count",
                                    "index",
                                ):
                                    batch[key] = value.to(device, non_blocking=True)
                        model.unet_injector.retain_for_backward = True
                        try:
                            with torch.autocast(device_type=torch.device(device).type, enabled=False), timer.scope("forward"):
                                loss, details = objective.compute_loss(batch)
                                loss = loss / (batch_size // micro)
                            if not torch.isfinite(loss):
                                raise FloatingPointError("Non-finite training loss")
                            with timer.scope("backward"):
                                loss.backward()
                        finally:
                            model.unet_injector.retain_for_backward = False
                            model.unet_injector.clear_active()
                        step_loss += details["total"] / (batch_size // micro)
                    with timer.scope("optimizer"):
                        torch.nn.utils.clip_grad_norm_(
                            params, 1.0, error_if_nonfinite=True
                        )
                        optimizer.step()
                        scheduler.step()
                    state["offset"] += batch_size
                    state["global_step"] += 1
                    state["loss_sum"] += step_loss
                    state["loss_count"] += 1
                    if state["global_step"] % budget["checkpoint_every"] == 0:
                        with timer.scope("checkpoint"):
                            save("last.pt")
                    atomic_json(
                        run / "steps" / f"{state['global_step']:08d}.json",
                        dict(
                            epoch=epoch + 1,
                            step=state["global_step"],
                            loss=step_loss,
                            stages=timer.stages,
                            memory=memory(device),
                            learning_rate=scheduler.get_last_lr()[0],
                        ),
                    )
                    print(
                        f"epoch={epoch + 1} step={state['global_step']} loss={step_loss:.6f}",
                        flush=True,
                    )
                mean = state["loss_sum"] / state["loss_count"]
                improved = mean < state["best"]
                if improved:
                    state["best"] = mean
                state.update(epoch=epoch + 1, offset=0, loss_sum=0.0, loss_count=0)
                atomic_json(
                    run / "epochs" / f"{epoch + 1:04d}.json",
                    dict(
                        epoch=epoch + 1,
                        global_step=state["global_step"],
                        mean_loss=mean,
                    ),
                )
                if improved:
                    save("best.pt")
                save("last.pt")
            save("final.pt")
            atomic_csv(
                run / "training_history.csv",
                [read_json(p) for p in sorted((run / "epochs").glob("*.json"))],
            )
            atomic_json(
                run / "complete.json",
                dict(
                    complete=True,
                    epochs=budget["epochs"],
                    global_step=state["global_step"],
                    best_loss=state["best"],
                ),
            )
        finally:
            model.unet_injector.retain_for_backward = False
            model.unet_injector.clear_active()
            model.unet_injector.remove_hooks()

            del loader
            if "iterator" in locals():
                del iterator
            objective = model = None
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    return run / "checkpoints/best.pt"
