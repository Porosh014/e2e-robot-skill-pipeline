"""Small helpers shared by training and evaluation."""

from __future__ import annotations

from pathlib import Path


def unique_dir(path: Path) -> Path:
    """Never overwrite an earlier run: if `path` exists, return path_run2, path_run3, ... instead."""
    path = Path(path)
    if not path.exists():
        return path
    i = 2
    while (candidate := path.with_name(f"{path.name}_run{i}")).exists():
        i += 1
    return candidate
