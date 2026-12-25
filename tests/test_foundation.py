"""Unit tests for Milestone 0.1: seeding, YAML config loader, and run directory creator."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.utils import (
    amp_autocast,
    create_run_dir,
    load_config,
    load_yaml,
    resolve_amp_dtype,
    resolve_device,
    set_global_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def test_set_global_seed_reproducibility() -> None:
    """Identical seeds produce identical Python, NumPy, and PyTorch random draws."""
    set_global_seed(123, deterministic=True)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.randn(4, 4)
    torch_a = torch.randn(4, 4)

    set_global_seed(123, deterministic=True)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.randn(4, 4)
    torch_b = torch.randn(4, 4)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.equal(torch_a, torch_b)

    if torch.cuda.is_available():
        set_global_seed(123, deterministic=True)
        cuda_a = torch.randn(4, 4, device="cuda")
        set_global_seed(123, deterministic=True)
        cuda_b = torch.randn(4, 4, device="cuda")
        assert torch.equal(cuda_a, cuda_b)

    # Restore default non-deterministic mode for subsequent tests.
    set_global_seed(42, deterministic=False)


def test_set_global_seed_rejects_negative() -> None:
    """Negative seeds raise a ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        set_global_seed(-1)


def test_load_base_config_and_overrides() -> None:
    """Base YAML loads cleanly and dot-separated overrides parse typed values."""
    cfg = load_config(
        BASE_CONFIG,
        overrides=[
            "reproducibility.seed=777",
            "compute.compile=true",
            "experiment.run_name=unit_test_run",
            "logging.plot_dpi=200",
        ],
    )
    assert cfg["reproducibility"]["seed"] == 777
    assert cfg["compute"]["compile"] is True
    assert cfg["experiment"]["run_name"] == "unit_test_run"
    assert cfg["logging"]["plot_dpi"] == 200


def test_load_config_inheritance(tmp_path: Path) -> None:
    """Child YAML with _base_ inherits parent keys and overrides selectively."""
    parent = tmp_path / "base.yaml"
    child = tmp_path / "child.yaml"
    parent.write_text(
        "experiment:\n  phase: p0\n  run_name: base\nmodel:\n  dim: 64\n  loops: 4\n",
        encoding="utf-8",
    )
    child.write_text(
        "_base_: base.yaml\nexperiment:\n  run_name: child\nmodel:\n  loops: 8\n",
        encoding="utf-8",
    )

    cfg = load_config(child)
    assert "_base_" not in cfg
    assert cfg["experiment"]["phase"] == "p0"
    assert cfg["experiment"]["run_name"] == "child"
    assert cfg["model"]["dim"] == 64
    assert cfg["model"]["loops"] == 8


def test_create_run_dir_and_snapshot(tmp_path: Path) -> None:
    """Run directory creator builds expected layout, snapshots config, and avoids collisions."""
    cfg = load_config(
        BASE_CONFIG,
        overrides=[
            f"experiment.output_root={tmp_path.as_posix()}",
            "experiment.phase=phase0_test",
            "experiment.run_name=alpha",
        ],
    )
    run_a = create_run_dir(cfg, timestamp="20261225_150000")
    run_b = create_run_dir(cfg, timestamp="20261225_150000")

    assert run_a.root.is_dir()
    assert run_a.plots.is_dir()
    assert run_a.samples.is_dir()
    assert run_a.checkpoints.is_dir()
    assert run_a.config_snapshot.is_file()
    assert run_a.root != run_b.root
    assert run_b.root.name.endswith("_01")

    restored = load_yaml(run_a.config_snapshot)
    assert restored == cfg


def test_device_and_amp_autocast() -> None:
    """Device resolution and AMP autocast context run cleanly on CPU and CUDA."""
    cpu_dev = resolve_device("cpu")
    assert cpu_dev.type == "cpu"
    assert resolve_amp_dtype("float32", cpu_dev) is None
    assert resolve_amp_dtype("bfloat16", cpu_dev) == torch.bfloat16

    x = torch.randn(2, 4, device=cpu_dev)
    with amp_autocast(cpu_dev, "bfloat16"):
        y = x @ x.T
    assert torch.isfinite(y).all()

    auto_dev = resolve_device("auto")
    if torch.cuda.is_available():
        assert auto_dev.type == "cuda"
        xg = torch.randn(2, 4, device=auto_dev)
        with amp_autocast(auto_dev, "bfloat16"):
            yg = xg @ xg.T
        assert torch.isfinite(yg).all()
