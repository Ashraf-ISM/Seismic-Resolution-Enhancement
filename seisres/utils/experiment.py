"""Experiment run directories and provenance metadata.

Layout of a run::

    <output_root>/<experiment_name>/
        config.yaml      fully resolved configuration
        metadata.json    time, git commit, seed, dataset, stage, environment
        metrics.json     written by evaluation code
        checkpoint.pt    written by training code
        logs/ figures/ predictions/
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from seisres.utils.config import save_config
from seisres.utils.repro import environment_info, get_git_commit

RUN_SUBDIRS = ("logs", "figures", "predictions")


def project_root() -> Path:
    """Root against which relative config paths resolve ($SEISRES_ROOT or cwd)."""
    return Path(os.environ.get("SEISRES_ROOT", Path.cwd())).resolve()


def resolve_path(path: str | Path, root: str | Path | None = None) -> Path:
    """Resolve a config path; absolute paths are returned unchanged."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (Path(root) if root is not None else project_root()) / p


def create_run_dir(
    cfg: Mapping[str, Any],
    timestamp: bool = True,
    root: str | Path | None = None,
) -> Path:
    """Create a fresh run directory, save config + metadata, and return it.

    Raises ``FileExistsError`` rather than overwriting an existing run.
    """
    name = cfg["experiment"]["name"]
    if timestamp:
        name = f"{name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = resolve_path(cfg["paths"]["output_root"], root) / name
    run_dir.mkdir(parents=True, exist_ok=False)
    for sub in RUN_SUBDIRS:
        (run_dir / sub).mkdir()

    save_config(cfg, run_dir / "config.yaml")
    write_json(run_metadata(cfg), run_dir / "metadata.json")
    return run_dir


def run_metadata(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Provenance record saved with every run (and every checkpoint)."""
    physics = cfg.get("physics", {})
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(project_root()),
        "seed": cfg["experiment"]["seed"],
        "experiment": cfg["experiment"]["name"],
        "stage": cfg["experiment"].get("stage"),
        "dataset": cfg.get("data", {}).get("dataset"),
        "model": cfg.get("model"),
        "loss_weights": cfg.get("loss"),
        "wavelet": cfg.get("wavelet"),
        "q": physics.get("attenuation", {}).get("q"),
        "environment": environment_info(),
    }


def write_json(obj: Any, path: str | Path, overwrite: bool = False) -> Path:
    """Write JSON; refuses to overwrite unless ``overwrite=True``."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=str)
    return path
