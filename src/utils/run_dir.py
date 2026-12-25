"""Run directory creation and configuration snapshotting."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.utils.config import save_config

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class RunPaths:
    """Standardized artifact paths inside a single experiment run folder."""

    root: Path
    plots: Path
    samples: Path
    checkpoints: Path
    config_snapshot: Path
    log_file: Path
    metrics_csv: Path
    metrics_jsonl: Path


def _sanitize_token(value: str, field_name: str) -> str:
    """Sanitize a phase or run name for safe cross-platform directory creation."""
    cleaned = _SAFE_TOKEN_RE.sub("_", value.strip()).strip("._-")
    if not cleaned:
        raise ValueError(f"Config field 'experiment.{field_name}' cannot be empty.")
    return cleaned


def create_run_dir(
    config: Mapping[str, Any],
    timestamp: str | None = None,
) -> RunPaths:
    """Create a self-contained run directory and snapshot the active YAML config.

    Directory layout::

        <output_root>/<phase>/<run_name>_<timestamp>/
        ├── config.yaml
        ├── plots/
        └── checkpoints/

    Args:
        config: Resolved configuration dictionary containing an ``experiment``
            section with ``output_root``, ``phase``, and ``run_name``.
        timestamp: Optional explicit timestamp string (defaults to local
            ``YYYYMMDD_HHMMSS``).

    Returns:
        ``RunPaths`` describing all standard files and subdirectories.
    """
    experiment = config.get("experiment")
    if not isinstance(experiment, Mapping):
        raise KeyError("Configuration must contain an 'experiment' mapping.")

    for required_key in ("output_root", "phase", "run_name"):
        if required_key not in experiment:
            raise KeyError(
                f"Missing required key 'experiment.{required_key}' in configuration."
            )

    output_root = Path(str(experiment["output_root"]))
    phase = _sanitize_token(str(experiment["phase"]), "phase")
    run_name = _sanitize_token(str(experiment["run_name"]), "run_name")
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

    base_run_dir = output_root / phase / f"{run_name}_{stamp}"
    run_dir = base_run_dir
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / phase / f"{run_name}_{stamp}_{suffix:02d}"
        suffix += 1

    plots_dir = run_dir / "plots"
    samples_dir = plots_dir / "samples"
    checkpoints_dir = run_dir / "checkpoints"
    samples_dir.mkdir(parents=True, exist_ok=False)
    checkpoints_dir.mkdir(parents=True, exist_ok=False)

    config_snapshot = save_config(config, run_dir / "config.yaml")

    return RunPaths(
        root=run_dir,
        plots=plots_dir,
        samples=samples_dir,
        checkpoints=checkpoints_dir,
        config_snapshot=config_snapshot,
        log_file=run_dir / "train.log",
        metrics_csv=run_dir / "metrics.csv",
        metrics_jsonl=run_dir / "metrics.jsonl",
    )
