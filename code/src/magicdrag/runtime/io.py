

from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import time


def process_alive(pid):

    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            if ctypes.get_last_error() == 87:
                return False
            raise OSError(ctypes.get_last_error(), "Cannot inspect lock owner")
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise OSError(ctypes.get_last_error(), "Cannot read process state")
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_torch(path, value):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def source_identity():
    root = Path(__file__).resolve().parents[1]
    return {
        p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob("*.py"))
    }


def model_identity(path, require_pipeline=True):

    root = Path(path)
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in (
            ".json",
            ".safetensors",
            ".bin",
            ".txt",
            ".model",
            ".tiktoken",
        ):
            stat = p.stat()
            files[p.relative_to(root).as_posix()] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
            if p.suffix not in (".safetensors", ".bin"):
                files[p.relative_to(root).as_posix()]["sha256"] = sha256(p)
    if require_pipeline and "model_index.json" not in files:
        raise ValueError(f"Not a local Diffusers model directory: {root}")
    if not files:
        raise ValueError(f"No model files found: {root}")
    return {"path": str(root.resolve()), "files": files}


def backbone_identity(cfg):
    result = {"base": model_identity(cfg["paths"]["model"])}
    if cfg["backbone"] == "sd15":
        for key in ("lcm_lora", "taesd"):
            result[key] = model_identity(cfg["paths"][key], require_pipeline=False)
    return result


@contextmanager
def run_lock(run):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    path = run / ".lock"
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            owner = read_json(path)
            if owner.get("host") != socket.gethostname():
                raise RuntimeError(
                    f"Run locked by another host: {owner}; inspect {path}"
                )
            try:
                alive = process_alive(int(owner["pid"]))
            except OSError:
                raise RuntimeError(f"Cannot establish lock owner state: {path}")
            else:
                if alive:
                    raise RuntimeError(f"Run already active: {owner}")
                path.unlink()
    else:
        raise RuntimeError(f"Could not acquire {path}")
    try:
        os.write(
            fd,
            json.dumps(
                {"pid": os.getpid(), "host": socket.gethostname(), "time": time.time()}
            ).encode(),
        )
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)


def establish_run(run, identity):
    path = Path(run) / "manifest.json"
    expected = digest(identity)
    if path.exists():
        manifest = read_json(path)
        if manifest["run_id"] != expected:
            raise ValueError(
                "Run configuration/code/data/model/checkpoint changed; use a new --output directory"
            )
        return manifest
    manifest = {"run_id": expected, "identity": identity}
    atomic_json(path, manifest)
    return manifest
