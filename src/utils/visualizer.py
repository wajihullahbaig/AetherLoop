"""Qualitative visualizers exporting per-loop JPG strips and benchmark comparison plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def _tensor_to_display_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a ``[C, H, W]`` tensor in ``[0, 1]`` to an ``[H, W, 3]`` float32 NumPy image."""
    img = tensor.detach().float().cpu().clamp(0.0, 1.0)
    if img.shape[0] == 1:
        img = img.repeat(3, 1, 1)
    elif img.shape[0] > 3:
        img = img[:3]
    return img.permute(1, 2, 0).numpy()


def save_warp_progression_strip(
    warped_images: torch.Tensor,
    loop_warped: Sequence[torch.Tensor],
    clean_images: torch.Tensor,
    output_path: str | Path,
    max_samples: int = 4,
    dpi: int = 150,
    title: str | None = None,
) -> Path:
    """Export a high-DPI JPG grid showing progressive grid straightening across ``t=1..T``.

    Columns: ``[Warped Input] | [Loop t=1] | ... | [Loop t=T] | [Clean GT Target]``

    Args:
        warped_images: Distorted input batch ``[B, C, H, W]``.
        loop_warped: Sequence of ``T`` warped outputs, each ``[B, C, H, W]``.
        clean_images: Ground-truth canonical targets ``[B, C, H, W]``.
        output_path: Destination ``.jpg`` file path.
        max_samples: Maximum number of rows (samples) to display.
        dpi: JPEG export DPI.
        title: Optional suptitle.

    Returns:
        Path to the saved JPEG file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    num_samples = min(int(max_samples), int(warped_images.shape[0]))
    num_loops = len(loop_warped)
    num_cols = num_loops + 2  # Input + T loops + GT

    fig, axes = plt.subplots(
        num_samples,
        num_cols,
        figsize=(2.3 * num_cols, 2.3 * num_samples),
        squeeze=False,
    )

    col_titles = ["Warped Input"] + [f"Loop t={t}" for t in range(1, num_loops + 1)] + ["Clean GT"]

    for row in range(num_samples):
        row_tensors = (
            [warped_images[row]]
            + [loop_warped[t][row] for t in range(num_loops)]
            + [clean_images[row]]
        )
        for col, tensor in enumerate(row_tensors):
            ax = axes[row, col]
            ax.imshow(_tensor_to_display_image(tensor))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(col_titles[col], fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"Sample {row + 1}", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    else:
        fig.tight_layout()

    fig.savefig(out, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def save_benchmark_comparison_plot(
    runs_summary: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Export a 2x2 comparative JPG bar chart (e.g. T=1 vs T=4 on EPE, IoU, VRAM, Latency).

    Args:
        runs_summary: Mapping ``label -> {"val_epe": ..., "val_iou": ...,
            "peak_vram_mb": ..., "latency_ms": ...}``.
        output_path: Destination ``.jpg`` path.
        dpi: JPEG export DPI.

    Returns:
        Path to the saved JPEG file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = list(runs_summary.keys())
    metrics_spec = [
        ("val_epe", "Val Endpoint Error (Lower is Better)", "#1f77b4"),
        ("val_iou", "Val Mask IoU (Higher is Better)", "#2ca02c"),
        ("peak_vram_mb", "Peak GPU VRAM (MB)", "#d62728"),
        ("latency_ms", "Val Latency (ms / batch)", "#ff7f0e"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (key, panel_title, color) in zip(axes.flat, metrics_spec):
        values = [float(runs_summary[lbl].get(key, 0.0)) for lbl in labels]
        bars = ax.bar(labels, values, color=color, alpha=0.85, width=0.5)
        ax.set_title(panel_title, fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.4f}" if key in ("val_epe", "val_iou") else f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("Phase 1 Vision IGSL Benchmark Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def save_ocr_unmasking_strip(
    warped_images: torch.Tensor,
    straightened_images: torch.Tensor,
    clean_images: torch.Tensor,
    unmasking_history: Sequence[torch.Tensor],
    gt_texts: Sequence[str],
    tokenizer: object,
    output_path: str | Path,
    max_samples: int = 4,
    dpi: int = 150,
    title: str | None = None,
) -> Path:
    """Export a JPG visualizing pixel-space dewarping alongside token-space unmasking steps.

    Each row displays:
      ``[Warped Input] | [Straightened IGSL] | [Clean GT] | [Step 0..K Unmasking Trace]``
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    num_samples = min(int(max_samples), int(warped_images.shape[0]))
    fig, axes = plt.subplots(
        num_samples,
        4,
        figsize=(15.5, 2.2 * num_samples),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.9]},
        squeeze=False,
    )

    col_titles = [
        "Warped Input",
        "Straightened (IGSL)",
        "Clean GT",
        "Iterative Masked-Diffusion Unmasking",
    ]
    mask_id = int(getattr(tokenizer, "MASK_ID", 1))
    pad_id = int(getattr(tokenizer, "PAD_ID", 0))
    decode_fn = getattr(tokenizer, "decode")

    for row in range(num_samples):
        imgs = [warped_images[row], straightened_images[row], clean_images[row]]
        for col, img_t in enumerate(imgs):
            ax = axes[row, col]
            ax.imshow(_tensor_to_display_image(img_t))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(col_titles[col], fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"Sample {row + 1}", fontsize=9)

        ax_txt = axes[row, 3]
        ax_txt.axis("off")
        if row == 0:
            ax_txt.set_title(col_titles[3], fontsize=10, fontweight="bold")

        lines: list[str] = []
        for step_idx, step_tokens in enumerate(unmasking_history):
            ids = step_tokens[row].detach().cpu().tolist()
            rendered_chars: list[str] = []
            for tid in ids:
                if tid == mask_id:
                    rendered_chars.append("_")
                elif tid == pad_id:
                    rendered_chars.append("·")
                else:
                    ch = decode_fn([tid], strip_special=True)
                    rendered_chars.append(ch if ch else " ")
            pretty = "".join(rendered_chars).rstrip("·")
            lines.append(f"Step {step_idx}: {pretty}")

        final_pred = decode_fn(unmasking_history[-1][row], strip_special=True)
        gt = gt_texts[row]
        matched = final_pred == gt
        status_tag = "MATCH" if matched else "DIFF"
        lines.append(f"Pred  : {final_pred}  [{status_tag}]")
        lines.append(f"Target: {gt}")

        ax_txt.text(
            0.02,
            0.95,
            "\n".join(lines),
            va="top",
            ha="left",
            fontsize=8.5,
            family="monospace",
            color="#1b5e20" if matched else "#222222",
            transform=ax_txt.transAxes,
        )

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    else:
        fig.tight_layout()

    fig.savefig(out, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def save_ocr_benchmark_comparison_plot(
    runs_summary: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Export a 2x2 comparative JPG bar chart for Phase 2 OCR (CER, WER, VRAM, Latency)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = list(runs_summary.keys())
    metrics_spec = [
        ("val_cer", "Val CER (Lower is Better)", "#1f77b4"),
        ("val_wer", "Val WER (Lower is Better)", "#9467bd"),
        ("peak_vram_mb", "Peak GPU VRAM (MB)", "#d62728"),
        ("latency_ms", "Val Decode Latency (ms / batch)", "#ff7f0e"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (key, panel_title, color) in zip(axes.flat, metrics_spec):
        values = [float(runs_summary[lbl].get(key, 0.0)) for lbl in labels]
        bars = ax.bar(labels, values, color=color, alpha=0.85, width=0.45)
        ax.set_title(panel_title, fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.4f}" if key in ("val_cer", "val_wer") else f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle(
        "Phase 2 OCR Benchmark: Dual-Space Looped vs. Autoregressive Baseline",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def save_rgb_generation_panel(
    sample_grid_01: torch.Tensor,
    loop_progression_01: Sequence[torch.Tensor],
    output_path: str | Path,
    labels: Sequence[int] | None = None,
    class_names: Sequence[str] | None = None,
    dpi: int = 150,
    title: str | None = None,
) -> Path:
    """Export a combined JPG: 4x4 generated RGB grid (left) + per-loop progression strip (right).

    Args:
        sample_grid_01: ``[B, 3, H, W]`` generated RGB images in ``[0, 1]`` (up to 16 shown).
        loop_progression_01: Sequence of ``T`` tensors ``[B, 3, H, W]`` in ``[0, 1]``
            capturing clean estimates ``x_hat_1^(k)`` across internal loops ``k = 1..T``.
        output_path: Destination ``.jpg`` path.
        labels: Optional integer class labels for the batch.
        class_names: Optional mapping from class ID to human-readable name.
        dpi: JPEG DPI.
        title: Optional figure title.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    num_loops = len(loop_progression_01)
    prog_rows = min(4, int(sample_grid_01.shape[0]))
    prog_cols = num_loops + 1  # Loop k=1..T + Final ODE output

    total_cols = 4 + 1 + prog_cols  # 4 grid cols + 1 spacer + prog_cols
    fig = plt.figure(figsize=(1.85 * total_cols, 7.6))
    gs = fig.add_gridspec(4, total_cols, wspace=0.14, hspace=0.28)

    # Left: 4x4 generated RGB sample grid
    n_grid = min(16, int(sample_grid_01.shape[0]))
    for idx in range(n_grid):
        r, c = divmod(idx, 4)
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(_tensor_to_display_image(sample_grid_01[idx]))
        ax.set_xticks([])
        ax.set_yticks([])
        if labels is not None and idx < len(labels):
            lbl_id = int(labels[idx])
            lbl_str = (
                class_names[lbl_id]
                if class_names is not None and 0 <= lbl_id < len(class_names)
                else f"cls {lbl_id}"
            )
            ax.set_title(lbl_str, fontsize=8)

    # Right: 4 x (T+1) per-loop progression strip
    prog_col_titles = [f"Loop k={k}" for k in range(1, num_loops + 1)] + ["Final ODE"]
    for r in range(prog_rows):
        row_imgs = [loop_progression_01[k][r] for k in range(num_loops)] + [sample_grid_01[r]]
        for c_off, img_t in enumerate(row_imgs):
            ax = fig.add_subplot(gs[r, 5 + c_off])
            ax.imshow(_tensor_to_display_image(img_t))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(prog_col_titles[c_off], fontsize=8.5, fontweight="bold")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.savefig(out, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def save_flops_matched_benchmark_plot(
    results: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
    dpi: int = 150,
    title: str = "Looped Flow-Matching: Loop Depth (T) vs. ODE Steps (S) at Matched FLOPs",
) -> Path:
    """Export a 2x2 comparative JPG for Phase 3 matched-FLOPs sampling (S steps x T loops)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = list(results.keys())
    metrics_spec = [
        ("proxy_fid", "Proxy Frechet Distance (Lower is Better)", "#1f77b4"),
        ("color_mean_l1", "RGB Mean L1 Divergence (Lower is Better)", "#2ca02c"),
        ("color_std_l1", "RGB Std L1 Divergence (Lower is Better)", "#9467bd"),
        ("latency_ms", "Sampling Latency (ms / batch)", "#ff7f0e"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    for ax, (key, panel_title, color) in zip(axes.flat, metrics_spec):
        values = [float(results[lbl].get(key, 0.0)) for lbl in labels]
        bars = ax.bar(labels, values, color=color, alpha=0.85, width=0.5)
        ax.set_title(panel_title, fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.4f}" if "color" in key else f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def save_spectrogram_generation_panel(
    sample_mels: torch.Tensor,
    loop_progression: Sequence[torch.Tensor],
    output_path: str | Path,
    labels: Sequence[int] | None = None,
    class_names: Sequence[str] | None = None,
    dpi: int = 150,
    title: str | None = None,
) -> Path:
    """Export a combined JPG: generated Mel-spectrogram grid (left) + per-loop refinement strip (right).

    Args:
        sample_mels: ``[B, 1, F, T]`` generated spectrograms in ``[-1, 1]`` (up to 8 shown).
        loop_progression: Sequence of ``T_loops`` tensors ``[B, 1, F, T]`` in ``[-1, 1]``.
        output_path: Destination ``.jpg`` path.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    num_loops = len(loop_progression)
    prog_rows = min(4, int(sample_mels.shape[0]))
    prog_cols = num_loops + 1
    total_cols = 2 + 1 + prog_cols  # 2x4 grid on left + spacer + 4x(T+1) on right

    fig = plt.figure(figsize=(2.0 * total_cols, 7.6))
    gs = fig.add_gridspec(4, total_cols, wspace=0.16, hspace=0.30)

    n_grid = min(8, int(sample_mels.shape[0]))
    for idx in range(n_grid):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(gs[r, c])
        spec = sample_mels[idx, 0].detach().float().cpu().numpy()
        ax.imshow(spec, origin="lower", aspect="auto", cmap="magma", vmin=-1.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        if labels is not None and idx < len(labels):
            lbl_id = int(labels[idx])
            lbl_str = (
                class_names[lbl_id]
                if class_names is not None and 0 <= lbl_id < len(class_names)
                else f"cls {lbl_id}"
            )
            ax.set_title(lbl_str, fontsize=8.5)

    prog_titles = [f"Loop k={k}" for k in range(1, num_loops + 1)] + ["Final ODE"]
    for r in range(prog_rows):
        row_specs = [loop_progression[k][r, 0] for k in range(num_loops)] + [sample_mels[r, 0]]
        for c_off, spec_t in enumerate(row_specs):
            ax = fig.add_subplot(gs[r, 3 + c_off])
            ax.imshow(
                spec_t.detach().float().cpu().numpy(),
                origin="lower",
                aspect="auto",
                cmap="magma",
                vmin=-1.0,
                vmax=1.0,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(prog_titles[c_off], fontsize=8.5, fontweight="bold")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.savefig(out, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out
