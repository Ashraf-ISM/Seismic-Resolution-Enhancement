"""Smoke tests: the package and all planned modules import, environment is sane."""

from __future__ import annotations

import importlib
import sys

import pytest

MODULES = [
    "seisres",
    "seisres.utils",
    "seisres.data.synthetic",
    "seisres.data.field",
    "seisres.data.wells",
    "seisres.data.dataset",
    "seisres.data.preprocessing",
    "seisres.physics.wavelets",
    "seisres.physics.attenuation",
    "seisres.physics.forward",
    "seisres.physics.estimate",
    "seisres.models.unet",
    "seisres.losses.losses",
    "seisres.losses.uncertainty",
    "seisres.baselines.whitening",
    "seisres.baselines.sparse_spike",
    "seisres.baselines.inverse_q",
    "seisres.training.train",
    "seisres.training.stages",
    "seisres.training.callbacks",
    "seisres.inference.infer",
    "seisres.evaluation.metrics",
    "seisres.evaluation.blind_well",
    "seisres.evaluation.wedge",
    "seisres.evaluation.hallucination",
    "seisres.evaluation.uncertainty",
    "seisres.visualization.sections",
    "seisres.visualization.spectra",
    "seisres.visualization.well_tie",
    "seisres.visualization.uncertainty",
    "seisres.welltie",
    "seisres.welltie.pipeline",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_python_version() -> None:
    assert sys.version_info >= (3, 11)


def test_version_string() -> None:
    import seisres

    assert isinstance(seisres.__version__, str)


def test_scientific_stack_imports() -> None:
    for mod in ("numpy", "scipy", "pandas", "matplotlib", "segyio", "lasio", "yaml", "torch"):
        importlib.import_module(mod)


def test_torch_cpu_autograd() -> None:
    torch = pytest.importorskip("torch")
    x = torch.linspace(-1.0, 1.0, 16, dtype=torch.float64, requires_grad=True)
    (x**2).sum().backward()
    assert torch.allclose(x.grad, 2 * x.detach())
