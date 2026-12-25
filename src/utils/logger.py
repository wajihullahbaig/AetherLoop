"""Structured console, file, CSV, and JSONL experiment logger."""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.utils.run_dir import RunPaths

_METADATA_COLUMNS: tuple[str, ...] = ("timestamp", "step", "epoch", "split")
_SUMMARY_PRIORITY_KEYS: tuple[str, ...] = (
    "loss",
    "train_loss",
    "val_loss",
    "lr",
    "grad_norm",
    "vram_mb",
    "samples_per_sec",
)


def get_peak_vram_mb(device: torch.device | None = None) -> float:
    """Return peak allocated CUDA memory in MiB, or ``0.0`` on CPU."""
    if not torch.cuda.is_available():
        return 0.0
    if device is not None and device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def format_eta(seconds: float | None) -> str:
    """Format a remaining duration in seconds into a compact human-readable string."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes:02d}m {secs:02d}s"
    return f"{secs:02d}s"


def _coerce_scalar(value: Any) -> float | int | str | None:
    """Convert tensors, NumPy scalars, or primitives into JSON/CSV-safe values."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"Expected scalar tensor for metric logging, got shape {tuple(value.shape)}."
            )
        value = value.detach().item()
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return float(value) if isinstance(value, float) else int(value)
    # Handle NumPy scalar types without importing numpy at runtime.
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        scalar = item_fn()
        if isinstance(scalar, (int, float)):
            return scalar
    return str(value)


def read_metrics_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read all metric records from a ``metrics.jsonl`` file."""
    jsonl_path = Path(path)
    if not jsonl_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


class ExperimentLogger:
    """Unified logger writing to console, ``train.log``, ``metrics.csv``, and ``metrics.jsonl``."""

    def __init__(
        self,
        run_paths: RunPaths,
        console: bool = True,
        logger_name: str | None = None,
    ) -> None:
        self.run_paths = run_paths
        self._records: list[dict[str, Any]] = []
        self._csv_columns: list[str] = list(_METADATA_COLUMNS)
        self._csv_initialized: bool = False

        name = logger_name or f"aetherloop.{run_paths.root.name}.{id(self)}"
        self._logger = logging.getLogger(name)
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handlers: list[logging.Handler] = []

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-5s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        self.run_paths.log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            self.run_paths.log_file, mode="a", encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        self._logger.addHandler(file_handler)
        self._handlers.append(file_handler)

        if console:
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(formatter)
            self._logger.addHandler(stream_handler)
            self._handlers.append(stream_handler)

    @property
    def records(self) -> list[dict[str, Any]]:
        """Return all metric records logged during this session."""
        return list(self._records)

    def info(self, message: str) -> None:
        """Write an informational message to console and ``train.log``."""
        self._logger.info(message)

    def warning(self, message: str) -> None:
        """Write a warning message to console and ``train.log``."""
        self._logger.warning(message)

    def error(self, message: str) -> None:
        """Write an error message to console and ``train.log``."""
        self._logger.error(message)

    def log_metrics(
        self,
        step: int,
        metrics: Mapping[str, Any],
        epoch: int | None = None,
        split: str = "train",
        eta_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Record a step's metrics to JSONL, CSV, and the formatted text log.

        Args:
            step: Global optimization or evaluation step.
            metrics: Mapping of metric names to scalar values (e.g. ``loss``,
                ``loop_loss_t1``, ``lr``, ``grad_norm``, ``vram_mb``,
                ``samples_per_sec``).
            epoch: Optional epoch index.
            split: Dataset split tag (typically ``"train"`` or ``"val"``).
            eta_seconds: Optional estimated seconds remaining.

        Returns:
            The serialized flat metric record dictionary.
        """
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": int(step),
            "epoch": int(epoch) if epoch is not None else "",
            "split": split,
        }
        for key, raw_val in metrics.items():
            record[str(key)] = _coerce_scalar(raw_val)

        self._records.append(record)
        self._append_jsonl(record)
        self._write_csv(record)
        self._logger.info(self._format_summary(record, eta_seconds=eta_seconds))
        return record

    def _append_jsonl(self, record: Mapping[str, Any]) -> None:
        with self.run_paths.metrics_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _write_csv(self, record: Mapping[str, Any]) -> None:
        new_keys = [k for k in record.keys() if k not in self._csv_columns]
        if new_keys or not self._csv_initialized:
            self._csv_columns.extend(new_keys)
            with self.run_paths.metrics_csv.open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=self._csv_columns, extrasaction="ignore"
                )
                writer.writeheader()
                for row in self._records:
                    writer.writerow({col: row.get(col, "") for col in self._csv_columns})
            self._csv_initialized = True
            return

        with self.run_paths.metrics_csv.open(
            "a", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=self._csv_columns, extrasaction="ignore"
            )
            writer.writerow({col: record.get(col, "") for col in self._csv_columns})

    @staticmethod
    def _format_summary(
        record: Mapping[str, Any],
        eta_seconds: float | None = None,
    ) -> str:
        split = record.get("split", "train")
        epoch = record.get("epoch", "")
        step = record.get("step", 0)
        parts: list[str] = [f"[{split}]"]
        if epoch != "":
            parts.append(f"epoch={epoch}")
        parts.append(f"step={step}")

        metric_keys = [k for k in record.keys() if k not in _METADATA_COLUMNS]
        ordered_keys = [k for k in _SUMMARY_PRIORITY_KEYS if k in metric_keys]
        ordered_keys.extend(k for k in metric_keys if k not in ordered_keys)

        for key in ordered_keys:
            val = record[key]
            if isinstance(val, float):
                if key == "lr":
                    parts.append(f"{key}={val:.3e}")
                elif key in ("vram_mb", "samples_per_sec"):
                    parts.append(f"{key}={val:.1f}")
                else:
                    parts.append(f"{key}={val:.4f}")
            elif val is not None and val != "":
                parts.append(f"{key}={val}")

        if eta_seconds is not None:
            parts.append(f"eta={format_eta(eta_seconds)}")
        return " | ".join(parts)

    def close(self) -> None:
        """Flush and release all underlying logging handlers."""
        for handler in self._handlers:
            handler.flush()
            handler.close()
            self._logger.removeHandler(handler)
        self._handlers.clear()

    def __enter__(self) -> ExperimentLogger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
