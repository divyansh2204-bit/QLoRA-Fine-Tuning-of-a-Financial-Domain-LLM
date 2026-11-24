"""Helpers shared by the Colab notebooks: GPU check, input zip discovery/unpacking, run metadata, output zip."""
from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any


class NoGPUError(RuntimeError):
    pass


def require_gpu() -> dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        raise NoGPUError(
            "\n\nNO GPU DETECTED. In Colab choose Runtime -> Change runtime type -> T4 GPU, then Runtime -> "
            "Restart session and run all cells again. Stopping here: nothing was generated or trained.\n")
    p = torch.cuda.get_device_properties(0)
    info = {"gpu": p.name, "vram_gb": round(p.total_memory / 1e9, 1), "capability": f"{p.major}.{p.minor}",
            "bf16_supported": torch.cuda.is_bf16_supported()}
    print(f"GPU OK: {info}")
    return info


def find_zip(pattern: str, search_dirs=("/content", ".")) -> Path | None:
    hits = []
    for d in search_dirs:
        hits += glob.glob(os.path.join(d, pattern))
    hits = sorted(set(hits), key=os.path.getmtime)
    return Path(hits[-1]) if hits else None


def safe_unzip(zip_path: str | Path, dest: str | Path) -> list[str]:
    """Unzip, refusing absolute paths or '..' components (zip-slip)."""
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for n in names:
            target = (dest / n).resolve()
            if not str(target).startswith(str(dest)):
                raise ValueError(f"unsafe path in zip: {n}")
        z.extractall(dest)
    return names


def env_metadata() -> dict[str, Any]:
    import importlib.metadata as md
    import torch
    pk = {}
    for p in ["torch", "transformers", "peft", "accelerate", "datasets", "bitsandbytes"]:
        try:
            pk[p] = md.version(p)
        except md.PackageNotFoundError:
            pk[p] = None
    meta = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": pk,
            "cuda": torch.version.cuda, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        meta["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                             "--format=csv,noheader"], capture_output=True, text=True,
                                            timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        meta["nvidia_smi"] = None
    return meta


def package_outputs(src_dir: str | Path, prefix: str, exclude_dirs: tuple[str, ...] = ()) -> Path:
    """Zip src_dir into /content/<prefix>_<timestamp>.zip (or ./ when not in Colab) and print its name."""
    src_dir = Path(src_dir)
    base = Path("/content") if Path("/content").exists() else Path(".")
    name = base / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and not any(part in exclude_dirs for part in p.relative_to(src_dir).parts):
                z.write(p, p.relative_to(src_dir).as_posix())
    size = name.stat().st_size / 1e6
    print("=" * 70)
    print(f"OUTPUT ZIP: {name.name}   ({size:.1f} MB)   full path: {name}")
    print("Download it from the Colab file browser (left sidebar, folder icon -> /content).")
    print("=" * 70)
    return name


def disk_free_gb(path: str = "/content") -> float:
    p = path if os.path.exists(path) else "."
    return shutil.disk_usage(p).free / 1e9
