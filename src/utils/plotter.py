"""Headless matplotlib plotter exporting high-DPI JPG training curves and dashboards."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils.logger import read_metrics_jsonl  # noqa: E402

_LOOP_LOSS_RE = re.compile(r"^(?:(?:train|val)_)?loop_loss_t(\d+)$")
_NON_KPI_KEYS: frozenset[str] = frozenset(
    {
        "timestamp",
        "step",
        "epoch",
        "split",
        "loss",
        "train_loss",
        "val_loss",
        "lr",
        "grad_norm",
        "core_grad_norm",
        "vram_mb",
        "samples_per_sec",
    }
)


def compute_ema(values: Sequence[float], alpha: float = 0.2) -> list[float]:
    """Compute an exponential moving average over a sequence of finite floats.

    Args:
        values: Input metric series.
        alpha: Smoothing factor in ``(0, 1]``. Higher values weight recent points more.

    Returns:
        Smoothed list of the same length as ``values``.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"EMA alpha must be in (0, 1], got {alpha}.")
    if not values:
        return []
    smoothed: list[float] = [float(values[0])]
    for val in values[1:]:
        smoothed.append(alpha * float(val) + (1.0 - alpha) * smoothed[-1])
    return smoothed


def _extract_series(
    records: Sequence[Mapping[str, Any]],
    key: str,
    split: str | None = None,
) -> tuple[list[int], list[float]]:
    """Extract ``(steps, values)`` for a numeric metric key, optionally filtered by split."""
    steps: list[int] = []
    values: list[float] = []
    for rec in records:
        if split is not None and rec.get("split") != split:
            continue
        raw = rec.get(key)
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
            steps.append(int(rec["step"]))
            values.append(float(raw))
    return steps, values


def _save_jpeg(fig: plt.Figure, output_path: Path, dpi: int) -> Path:
    """Save a Matplotlib figure as a high-DPI JPEG and close it to free memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        format="jpeg",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    return output_path


class MetricsPlotter:
    """Renders ``loss_curves.jpg``, ``per_loop_loss.jpg``, and ``metrics_overview.jpg``."""

    def __init__(
        self,
        plots_dir: str | Path,
        dpi: int = 150,
        ema_alpha: float = 0.2,
    ) -> None:
        self.plots_dir = Path(plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = int(dpi)
        self.ema_alpha = float(ema_alpha)

    def plot_from_jsonl(self, jsonl_path: str | Path) -> dict[str, Path]:
        """Load records from ``metrics.jsonl`` and export all standard JPG plots."""
        records = read_metrics_jsonl(jsonl_path)
        return self.plot_all(records)

    def plot_all(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Path]:
        """Generate all three standard training diagnostic JPG plots.

        Args:
            records: Sequence of flat metric dictionaries (as logged by ``ExperimentLogger``).

        Returns:
            Mapping from plot name (``loss_curves``, ``per_loop_loss``,
            ``metrics_overview``) to saved ``.jpg`` paths.
        """
        return {
            "loss_curves": self.plot_loss_curves(records),
            "per_loop_loss": self.plot_per_loop_loss(records),
            "metrics_overview": self.plot_metrics_overview(records),
        }

    def plot_loss_curves(self, records: Sequence[Mapping[str, Any]]) -> Path:
        """Export ``loss_curves.jpg`` showing raw and EMA-smoothed train vs. val loss."""
        fig, ax = plt.subplots(figsize=(9, 5))

        train_steps, train_loss = _extract_series(records, "loss", split="train")
        if not train_steps:
            train_steps, train_loss = _extract_series(records, "train_loss")

        val_steps, val_loss = _extract_series(records, "loss", split="val")
        if not val_steps:
            val_steps, val_loss = _extract_series(records, "val_loss")

        plotted = False
        if train_steps:
            ax.plot(
                train_steps,
                train_loss,
                color="#1f77b4",
                alpha=0.28,
                linewidth=1.2,
                label="Train Loss (raw)",
            )
            ax.plot(
                train_steps,
                compute_ema(train_loss, self.ema_alpha),
                color="#1f77b4",
                linewidth=2.2,
                label=f"Train Loss (EMA α={self.ema_alpha})",
            )
            plotted = True

        if val_steps:
            ax.plot(
                val_steps,
                val_loss,
                color="#d62728",
                alpha=0.35,
                linewidth=1.2,
                marker="o",
                markersize=3.5,
                label="Val Loss (raw)",
            )
            ax.plot(
                val_steps,
                compute_ema(val_loss, self.ema_alpha),
                color="#d62728",
                linewidth=2.2,
                label=f"Val Loss (EMA α={self.ema_alpha})",
            )
            plotted = True

        ax.set_title("Total Loss Curves (Train vs. Val)")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        if plotted:
            ax.legend(loc="best", frameon=True)
        else:
            ax.text(
                0.5,
                0.5,
                "No loss metrics logged yet",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        return _save_jpeg(fig, self.plots_dir / "loss_curves.jpg", self.dpi)

    def plot_per_loop_loss(self, records: Sequence[Mapping[str, Any]]) -> Path:
        """Export ``per_loop_loss.jpg`` overlaying Deep Supervision losses across depths."""
        fig, ax = plt.subplots(figsize=(9, 5))

        loop_keys_with_depth: dict[str, int] = {}
        for rec in records:
            for key in rec.keys():
                match = _LOOP_LOSS_RE.match(str(key))
                if match:
                    loop_keys_with_depth[str(key)] = int(match.group(1))

        sorted_keys = sorted(
            loop_keys_with_depth.items(),
            key=lambda item: (item[1], item[0]),
        )

        plotted = False
        cmap = plt.get_cmap("viridis")
        total = max(len(sorted_keys), 1)
        for idx, (key, depth) in enumerate(sorted_keys):
            # Prefer train split when both splits share the same key name.
            steps, values = _extract_series(records, key, split="train")
            if not steps:
                steps, values = _extract_series(records, key)
            if not steps:
                continue
            color = cmap(idx / max(total - 1, 1)) if total > 1 else cmap(0.5)
            ax.plot(
                steps,
                compute_ema(values, self.ema_alpha),
                color=color,
                linewidth=2.0,
                label=f"t={depth} ({key})",
            )
            ax.plot(steps, values, color=color, alpha=0.20, linewidth=1.0)
            plotted = True

        ax.set_title("Per-Loop Deep Supervision Losses (L_t=1 ... L_t=T)")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        if plotted:
            ax.legend(loc="best", frameon=True)
        else:
            ax.text(
                0.5,
                0.5,
                "No per-loop loss metrics (loop_loss_t*) logged yet",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        return _save_jpeg(fig, self.plots_dir / "per_loop_loss.jpg", self.dpi)

    def plot_metrics_overview(self, records: Sequence[Mapping[str, Any]]) -> Path:
        """Export ``metrics_overview.jpg`` 2x2 dashboard (KPIs, LR, grad norm, VRAM/throughput)."""
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        ax_kpi, ax_lr = axes[0, 0], axes[0, 1]
        ax_grad, ax_sys = axes[1, 0], axes[1, 1]

        # Panel 1: Modality-specific task KPIs
        kpi_keys: list[str] = []
        seen_kpis: set[str] = set()
        for rec in records:
            for key, val in rec.items():
                k = str(key)
                if k in _NON_KPI_KEYS or _LOOP_LOSS_RE.match(k) or k in seen_kpis:
                    continue
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    seen_kpis.add(k)
                    kpi_keys.append(k)

        kpi_plotted = False
        for key in sorted(kpi_keys):
            steps, vals = _extract_series(records, key)
            if steps:
                ax_kpi.plot(steps, vals, linewidth=1.8, marker=".", markersize=3, label=key)
                kpi_plotted = True
        ax_kpi.set_title("Task KPIs")
        ax_kpi.set_xlabel("Step")
        ax_kpi.set_ylabel("Metric Value")
        ax_kpi.grid(True, linestyle="--", alpha=0.35)
        if kpi_plotted:
            ax_kpi.legend(loc="best", fontsize=8)
        else:
            ax_kpi.text(
                0.5, 0.5, "No task KPIs logged", ha="center", va="center", transform=ax_kpi.transAxes
            )

        # Panel 2: Learning rate schedule
        lr_steps, lr_vals = _extract_series(records, "lr")
        if lr_steps:
            ax_lr.plot(lr_steps, lr_vals, color="#2ca02c", linewidth=2.0, label="LR")
            ax_lr.legend(loc="best", fontsize=8)
        else:
            ax_lr.text(
                0.5, 0.5, "No LR logged", ha="center", va="center", transform=ax_lr.transAxes
            )
        ax_lr.set_title("Learning Rate Schedule")
        ax_lr.set_xlabel("Step")
        ax_lr.set_ylabel("Learning Rate")
        ax_lr.grid(True, linestyle="--", alpha=0.35)

        # Panel 3: Gradient norms (global + recurrent core if present)
        gn_steps, gn_vals = _extract_series(records, "grad_norm")
        cgn_steps, cgn_vals = _extract_series(records, "core_grad_norm")
        grad_plotted = False
        if gn_steps:
            ax_grad.plot(gn_steps, gn_vals, color="#9467bd", linewidth=1.8, label="Global Grad Norm")
            grad_plotted = True
        if cgn_steps:
            ax_grad.plot(
                cgn_steps,
                cgn_vals,
                color="#ff7f0e",
                linewidth=1.8,
                linestyle="--",
                label="Core Grad Norm",
            )
            grad_plotted = True
        ax_grad.set_title("Gradient Norms")
        ax_grad.set_xlabel("Step")
        ax_grad.set_ylabel("L2 Norm")
        ax_grad.grid(True, linestyle="--", alpha=0.35)
        if grad_plotted:
            ax_grad.legend(loc="best", fontsize=8)
        else:
            ax_grad.text(
                0.5,
                0.5,
                "No gradient norms logged",
                ha="center",
                va="center",
                transform=ax_grad.transAxes,
            )

        # Panel 4: Peak VRAM (MB) & Throughput (samples/sec)
        vram_steps, vram_vals = _extract_series(records, "vram_mb")
        thr_steps, thr_vals = _extract_series(records, "samples_per_sec")
        ax_sys.set_title("Systems Health: Peak VRAM & Throughput")
        ax_sys.set_xlabel("Step")
        ax_sys.grid(True, linestyle="--", alpha=0.35)
        if vram_steps or thr_steps:
            lines = []
            labels = []
            if vram_steps:
                (line_v,) = ax_sys.plot(
                    vram_steps, vram_vals, color="#d62728", linewidth=1.8, label="Peak VRAM (MB)"
                )
                ax_sys.set_ylabel("Peak VRAM (MB)", color="#d62728")
                lines.append(line_v)
                labels.append("Peak VRAM (MB)")
            if thr_steps:
                ax_thr = ax_sys.twinx()
                (line_t,) = ax_thr.plot(
                    thr_steps,
                    thr_vals,
                    color="#17becf",
                    linewidth=1.8,
                    linestyle="--",
                    label="Throughput (samples/s)",
                )
                ax_thr.set_ylabel("Throughput (samples/s)", color="#17becf")
                lines.append(line_t)
                labels.append("Throughput (samples/s)")
            ax_sys.legend(lines, labels, loc="best", fontsize=8)
        else:
            ax_sys.text(
                0.5,
                0.5,
                "No system metrics logged",
                ha="center",
                va="center",
                transform=ax_sys.transAxes,
            )

        fig.suptitle("AetherLoop Metrics Overview", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        return _save_jpeg(fig, self.plots_dir / "metrics_overview.jpg", self.dpi)
