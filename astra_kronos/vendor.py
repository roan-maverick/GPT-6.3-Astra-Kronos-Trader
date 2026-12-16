# Edited manually.
"""Locate or download the official Kronos source code.

Kronos (https://github.com/shiyu-coder/Kronos, MIT License) is not published on PyPI.
This module fetches the source at a pinned commit, so every user runs the same code,
and puts it on `sys.path` so that `import model` resolves to Kronos.

Set `KRONOS_PATH` to use a clone you already have.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

KRONOS_REPO = "https://github.com/shiyu-coder/Kronos"
KRONOS_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
DEFAULT_MODEL = "NeoQuasar/Kronos-small"
DEFAULT_TOKENIZER = "NeoQuasar/Kronos-Tokenizer-base"

MODELS = {
    "kronos-mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "kronos-small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "kronos-base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}


def default_dir() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "astra-kronos" / f"Kronos-{KRONOS_COMMIT[:7]}"


def _is_kronos(path: Path) -> bool:
    return (path / "model" / "kronos.py").is_file()


def _clone(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    run = lambda *args: subprocess.run(["git", *args], cwd=dest, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("remote", "add", "origin", KRONOS_REPO)
    run("fetch", "-q", "--depth", "1", "origin", KRONOS_COMMIT)
    run("checkout", "-q", "FETCH_HEAD")


def _download_zip(dest: Path) -> None:
    url = f"https://codeload.github.com/shiyu-coder/Kronos/zip/{KRONOS_COMMIT}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        root = zf.namelist()[0].split("/")[0]
        tmp = dest.parent / f".{dest.name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        zf.extractall(tmp)
        shutil.rmtree(dest, ignore_errors=True)
        (tmp / root).rename(dest)
        shutil.rmtree(tmp, ignore_errors=True)


def ensure_kronos(path: str | Path | None = None, quiet: bool = False) -> Path:
    """Return a directory containing the Kronos `model` package and add it to sys.path."""
    candidates = [Path(p) for p in (path, os.environ.get("KRONOS_PATH")) if p]
    candidates.append(default_dir())
    for cand in candidates:
        if _is_kronos(cand):
            return _activate(cand)

    dest = candidates[0] if path or os.environ.get("KRONOS_PATH") else default_dir()
    if not quiet:
        print(f"Downloading Kronos source ({KRONOS_COMMIT[:7]}) to {dest}")
    try:
        if dest.exists():
            shutil.rmtree(dest)
        _clone(dest)
    except Exception:
        _download_zip(dest)
    if not _is_kronos(dest):
        raise RuntimeError(f"Kronos source not found in {dest}")
    return _activate(dest)


def _activate(path: Path) -> Path:
    path = path.resolve()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path
