"""Phase 5: Cross-Modal Synthesis & Loop Analysis CLI.

Aggregates logged ``metrics.jsonl`` runs across all four AetherLoop modalities
(Vision IGSL, Dual-Space OCR, Color ImageLoop-DiT, and AudioLoop-DiT) and exports
a unified 2x2 high-DPI JPG dashboard comparing:
  1. Normalized per-loop loss refinement (L_t / L_1 across t = 1..T)
  2. Optimal loop depth T* & relative gain from t=1 -> t=T
  3. Recurrent core gradient norm stability across modalities
  4. Peak GPU VRAM footprint (single-GPU budget audit)

Usage:
    python scripts/visualize_loops.py
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import select_optimal_loop_depth  # noqa: E402
from src.utils import read_metrics_jsonl  # noqa: E402

_LOOP_KEY_RE = re.compile(r"^loop_loss_t(\d+)$")


def _find_latest_looped_run(phase_dir: Path) -> Path | None:
    """Find the most recent run directory in ``phase_dir`` that logged multi-loop losses."""
    if not phase_dir.is_dir():
        return None
    candidates = sorted(
        [p for p in phase_dir.iterdir() if p.is_dir() and (p / "metrics.jsonl").is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for run_dir in candidates:
        records = read_metrics_jsonl(run_dir / "metrics.jsonl")
        for rec in records:
            if "loop_loss_t2" in rec:
                return run_dir
    return candidates[0] if candidates else None


def summarize_run_loops(run_dir: Path) -> dict[str, Any]:
    """Extract final per-loop losses, optimal T*, peak VRAM, and core grad norm stats."""
    records = read_metrics_jsonl(run_dir / "metrics.jsonl")
    if not records:
        raise ValueError(f"No metric records found in {run_dir / 'metrics.jsonl'}.")

    # Prefer final validation record with per-loop losses; fall back to final train record.
    loop_record: Mapping[str, Any] | None = None
    for split in ("val", "train"):
        for rec in reversed(records):
            if rec.get("split") == split and any(_LOOP_KEY_RE.match(str(k)) for k in rec):
                loop_record = rec
                break
        if loop_record is not None:
            break

    per_loop: list[tuple[int, float]] = []
    if loop_record is not None:
        for k, v in loop_record.items():
            m = _LOOP_KEY_RE.match(str(k))
            if m and isinstance(v, (int, float)):
                per_loop.append((int(m.group(1)), float(v)))
        per_loop.sort(key=lambda item: item[0])

    depths = [d for d, _ in per_loop]
    losses = [val for _, val in per_loop]
    norm_losses = [val / max(losses[0], 1e-8) for val in losses] if losses else []
    opt_t = select_optimal_loop_depth(losses, min_relative_gain=0.01) if losses else 1
    rel_gain_pct = (
        100.0 * (losses[0] - losses[-1]) / max(losses[0], 1e-8) if len(losses) >= 2 else 0.0
    )

    vrams = [float(r["vram_mb"]) for r in records if isinstance(r.get("vram_mb"), (int, float))]
    core_grads = [
        float(r["core_grad_norm"])
        for r in records
        if isinstance(r.get("core_grad_norm"), (int, float)) and float(r["core_grad_norm"]) > 0.0
    ]

    return {
        "run_dir": str(run_dir),
        "depths": depths,
        "losses": losses,
        "norm_losses": norm_losses,
        "optimal_t": opt_t,
        "rel_gain_pct": rel_gain_pct,
        "peak_vram_mb": max(vrams) if vrams else 0.0,
        "mean_core_grad_norm": (sum(core_grads) / len(core_grads)) if core_grads else 0.0,
    }


def generate_cross_modal_summary(
    modality_runs: Mapping[str, Path],
    output_path: str | Path,
    dpi: int = 150,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Generate the Phase 5 2x2 cross-modal synthesis JPG dashboard."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, dict[str, Any]] = {
        label: summarize_run_loops(path) for label, path in modality_runs.items()
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    ax_curve, ax_gain = axes[0, 0], axes[0, 1]
    ax_grad, ax_vram = axes[1, 0], axes[1, 1]

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]
    labels = list(summaries.keys())

    # Panel 1: Normalized Per-Loop Refinement (L_t / L_1)
    for idx, label in enumerate(labels):
        s = summaries[label]
        if s["depths"]:
            ax_curve.plot(
                s["depths"],
                s["norm_losses"],
                marker="o",
                linewidth=2.2,
                color=palette[idx % len(palette)],
                label=f"{label} (T*={s['optimal_t']})",
            )
    ax_curve.axhline(1.0, color="gray", linestyle=":", alpha=0.6)
    ax_curve.set_title("Normalized Per-Loop Refinement (L_t / L_1, Lower is Better)", fontweight="bold")
    ax_curve.set_xlabel("Loop Depth (t)")
    ax_curve.set_ylabel("Relative Loss (L_t / L_1)")
    ax_curve.grid(True, linestyle="--", alpha=0.35)
    ax_curve.legend(loc="best", fontsize=8.5)

    # Panel 2: Total Per-Loop Relative Error Reduction (%) & Optimal T*
    gains = [summaries[lbl]["rel_gain_pct"] for lbl in labels]
    bars = ax_gain.bar(labels, gains, color=palette[: len(labels)], alpha=0.85, width=0.5)
    ax_gain.set_title("Loop-1 -> Loop-T Relative Loss Reduction (%)", fontweight="bold")
    ax_gain.set_ylabel("Reduction (%)")
    ax_gain.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, lbl in zip(bars, labels):
        val = summaries[lbl]["rel_gain_pct"]
        opt_t = summaries[lbl]["optimal_t"]
        ax_gain.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.1f}%\n(T*={opt_t})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Panel 3: Mean Recurrent Core Gradient Norm
    cgrads = [summaries[lbl]["mean_core_grad_norm"] for lbl in labels]
    bars_g = ax_grad.bar(labels, cgrads, color=palette[: len(labels)], alpha=0.85, width=0.5)
    ax_grad.set_title("Recurrent Core Gradient Norm Stability (Mean L2)", fontweight="bold")
    ax_grad.set_ylabel("Mean Core Grad Norm")
    ax_grad.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars_g, cgrads):
        ax_grad.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Panel 4: Peak GPU VRAM Footprint (MB)
    vrams = [summaries[lbl]["peak_vram_mb"] for lbl in labels]
    bars_v = ax_vram.bar(labels, vrams, color=palette[: len(labels)], alpha=0.85, width=0.5)
    ax_vram.set_title("Single-GPU Peak VRAM Footprint (MB)", fontweight="bold")
    ax_vram.set_ylabel("Peak VRAM (MB)")
    ax_vram.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars_v, vrams):
        ax_vram.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.0f} MB",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.suptitle(
        "Project AetherLoop — Cross-Modal Recurrent-Depth Synthesis (Phases 1–4)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out, summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 5 cross-modal synthesis JPG plots.")
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Root outputs directory containing phase subfolders.",
    )
    parser.add_argument(
        "--out-file",
        type=Path,
        default=REPO_ROOT / "outputs" / "phase5_synthesis" / "cross_modal_summary.jpg",
        help="Destination JPG path for the synthesis dashboard.",
    )
    args = parser.parse_args(argv)

    phase_map = {
        "Phase 1\nVision IGSL": args.outputs_root / "phase1_vision_igsl",
        "Phase 2\nDual OCR": args.outputs_root / "phase2_ocr_dual",
        "Phase 3\nImageLoop-DiT": args.outputs_root / "phase3_image_loop_dit",
        "Phase 4\nAudioLoop-DiT": args.outputs_root / "phase4_audio_loop",
    }
    discovered: dict[str, Path] = {}
    for label, pdir in phase_map.items():
        found = _find_latest_looped_run(pdir)
        if found is not None:
            discovered[label] = found

    if not discovered:
        print(f"No completed runs found under {args.outputs_root}.")
        return 1

    out_path, summaries = generate_cross_modal_summary(discovered, output_path=args.out_file)
    print("\n=== Phase 5 Cross-Modal Synthesis ===")
    for label, s in summaries.items():
        clean_lbl = label.replace("\n", " ")
        print(
            f"{clean_lbl:<24} | T*={s['optimal_t']} | gain={s['rel_gain_pct']:5.1f}% | "
            f"core_grad={s['mean_core_grad_norm']:.3f} | peak_vram={s['peak_vram_mb']:.1f} MB"
        )
    print(f"Saved cross-modal summary plot: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
