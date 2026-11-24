"""Project-root-relative path resolution (works locally and inside the unzipped Colab bundle)."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("FINLLM_ROOT", Path(__file__).resolve().parents[2]))


def resolve(p: str | Path, base: Path | None = None) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (base or PROJECT_ROOT) / p
