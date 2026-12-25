"""Tests for run directories, provenance metadata, seeding and logging."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from seisres.utils.config import load_config
from seisres.utils.experiment import create_run_dir, resolve_path, write_json
from seisres.utils.logging import get_logger
from seisres.utils.repro import set_seed


@pytest.fixture
def cfg(config_dir: Path, tmp_path: Path) -> dict:
    return load_config(
        config_dir / "stage_a.yaml",
        overrides=[f"paths.output_root={tmp_path / 'outputs'}", "experiment.name=unit"],
    )


def test_create_run_dir_layout_and_metadata(cfg: dict) -> None:
    run = create_run_dir(cfg, timestamp=False)
    for sub in ("logs", "figures", "predictions"):
        assert (run / sub).is_dir()
    assert yaml.safe_load((run / "config.yaml").read_text()) == cfg
    meta = json.loads((run / "metadata.json").read_text())
    for key in ("created_utc", "git_commit", "seed", "dataset", "stage", "loss_weights", "wavelet", "q", "environment"):
        assert key in meta
    assert meta["seed"] == 42 and meta["stage"] == "A" and meta["dataset"] == "synthetic"


def test_run_dir_never_overwritten(cfg: dict) -> None:
    create_run_dir(cfg, timestamp=False)
    with pytest.raises(FileExistsError):
        create_run_dir(cfg, timestamp=False)


def test_write_json_refuses_overwrite(tmp_path: Path) -> None:
    p = write_json({"a": 1}, tmp_path / "m.json")
    with pytest.raises(FileExistsError):
        write_json({"a": 2}, p)
    write_json({"a": 2}, p, overwrite=True)
    assert json.loads(p.read_text()) == {"a": 2}


def test_resolve_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEISRES_ROOT", str(tmp_path))
    assert resolve_path("data/f3") == tmp_path.resolve() / "data/f3"
    assert resolve_path("/abs/x") == Path("/abs/x")


def test_set_seed_numpy_reproducible() -> None:
    set_seed(123)
    a = np.random.rand(5)
    set_seed(123)
    assert np.array_equal(a, np.random.rand(5))


def test_set_seed_torch_reproducible() -> None:
    torch = pytest.importorskip("torch")
    set_seed(7)
    a = torch.randn(5)
    set_seed(7)
    assert torch.equal(a, torch.randn(5))


def test_logger_file_and_no_duplicate_handlers(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    logger = get_logger("seisres.test", log_file=log)
    n = len(logger.handlers)
    logger = get_logger("seisres.test", log_file=log)
    assert len(logger.handlers) == n
    logger.info("hello")
    for h in logger.handlers:
        h.flush()
    assert "hello" in log.read_text()
