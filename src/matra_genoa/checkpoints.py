"""Hosted checkpoint registry and cached download helpers."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path

from tqdm.auto import tqdm

DEFAULT_MODEL_NAME = "Matra-Genoa-MPAS"

AVAILABLE_CHECKPOINTS = {
    "Matra-Genoa-MPAS": {
        "filename": "matra-v02.ckpt",
        "description": "Default public checkpoint trained on MPAS-style data.",
        "url": "https://alexandria.icams.rub.de/data/matra_checkpoints/matra-v02.ckpt",
    },
    "Matra-Genoa-MPAS-Med": {
        "filename": "matra-v02-med.ckpt",
        "description": "Medium public checkpoint trained on MPAS-style data.",
        "url": "https://alexandria.icams.rub.de/data/matra_checkpoints/matra-v02-med.ckpt",
    },
    "Matra-Genoa-MP": {
        "filename": "matraMP.ckpt",
        "description": "Public checkpoint trained on MP data.",
        "url": "https://alexandria.icams.rub.de/data/matra_checkpoints/matraMP.ckpt",
    },
}


def available_model_names() -> list[str]:
    """Return the public model names supported by this package."""

    return sorted(AVAILABLE_CHECKPOINTS)


def checkpoint_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Return the local cache directory used for downloaded checkpoints."""

    if root is not None:
        return Path(root).expanduser()

    env_root = os.environ.get("MATRA_CACHE_DIR")
    if env_root:
        return Path(env_root).expanduser()

    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "matra"

    return Path.home() / ".cache" / "matra"


def checkpoint_path(name: str, root: str | os.PathLike[str] | None = None) -> Path:
    """Return the cached local path for a named hosted checkpoint."""

    if name not in AVAILABLE_CHECKPOINTS:
        available = ", ".join(available_model_names())
        raise KeyError(f"Unknown model '{name}'. Available models: {available}")
    return checkpoint_root(root) / AVAILABLE_CHECKPOINTS[name]["filename"]


def download_checkpoint(
    name: str = DEFAULT_MODEL_NAME,
    root: str | os.PathLike[str] | None = None,
    *,
    verbose: bool = True,
) -> Path:
    """Download a named checkpoint into the local cache and return its path."""

    if name not in AVAILABLE_CHECKPOINTS:
        available = ", ".join(available_model_names())
        raise KeyError(f"Unknown model '{name}'. Available models: {available}")

    metadata = AVAILABLE_CHECKPOINTS[name]
    target = checkpoint_path(name, root)
    target.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Matra Genoa: downloading {name}")
        print(f"  URL: {metadata['url']}")
        print(f"  Cache: {target}")

    with urllib.request.urlopen(metadata["url"]) as response:
        total = int(response.headers.get("Content-Length", 0))
        with tempfile.NamedTemporaryFile(delete=False, dir=target.parent, suffix=".part") as tmp_file:
            tmp_path = Path(tmp_file.name)
            progress = tqdm(
                total=total if total > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {name}",
                disable=not verbose,
            )
            try:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    tmp_file.write(chunk)
                    progress.update(len(chunk))
            finally:
                progress.close()

    tmp_path.replace(target)

    if verbose:
        print(f"Matra Genoa: cached {name} at {target}")

    return target


def ensure_checkpoint(
    name: str = DEFAULT_MODEL_NAME,
    root: str | os.PathLike[str] | None = None,
    *,
    verbose: bool = True,
) -> Path:
    """Return a cached checkpoint path, downloading it if needed."""

    target = checkpoint_path(name, root)
    if target.exists():
        if verbose:
            print(f"Matra Genoa: using cached {name} at {target}")
        return target
    return download_checkpoint(name=name, root=root, verbose=verbose)
