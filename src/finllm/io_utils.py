"""Small I/O helpers (JSONL with append/resume semantics, YAML configs, zip packaging)."""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # a line truncated by a crash/disconnect while appending is skipped, never silently "repaired"
                print(f"[read_jsonl] skipping malformed line {i} in {path}")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Append and fsync, so that progress survives a kernel crash or disconnect."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    p = Path(path)
    # a crash can leave a half-written last line: start on a fresh line so the new rows are not glued to it
    needs_nl = p.exists() and p.stat().st_size > 0 and _last_byte(p) != b"\n"
    with open(path, "a", encoding="utf-8") as f:
        if needs_nl:
            f.write("\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _last_byte(p: Path) -> bytes:
    with open(p, "rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1)


def done_ids(path: str | Path, key: str = "id") -> set[str]:
    p = Path(path)
    return {r[key] for r in iter_jsonl(p) if key in r} if p.exists() else set()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def zip_paths(zip_path: str | Path, entries: dict[str, str | Path]) -> Path:
    """entries: {arcname: local file or directory}. Directories are added recursively (no __pycache__)."""
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, local in entries.items():
            local = Path(local)
            if local.is_dir():
                for p in sorted(local.rglob("*")):
                    if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                        z.write(p, f"{arc}/{p.relative_to(local).as_posix()}")
            else:
                z.write(local, arc)
    return zip_path
