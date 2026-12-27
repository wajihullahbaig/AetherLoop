"""Phase 9: Dynamic Adaptive Early-Exit Halting Benchmark on Trained LoopedConvNeXt-FM (28.13M).

Compares fixed loop depths (T=1, 2, 4) against convergence-based adaptive halting
(``compute_state_delta_ratio`` inside ``LoopedBlock``) across real Flowers-102
128x128 SD-VAE latents on semantic ``DINOv2-FID``, latency, and mean loop depth.

Usage:
    python scripts/benchmark_adaptive_halting.py
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import compute_state_delta_ratio  # noqa: E402
from src.data import denormalize_rgb  # noqa: E402
from src.models import LoopedConvNeXtFM  # noqa: E402
from src.priors import FrozenDINOv2Teacher, SobelFilter, compute_dinov2_fid  # noqa: E402
from src.utils import amp_autocast, resolve_device  # noqa: E402


@torch.no_grad()
def _decode_latents(
    vae: torch.nn.Module,
    latents: torch.Tensor,
    scaling_factor: float,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for i in range(0, latents.shape[0], batch_size):
        z = latents[i : i + batch_size].to(device, dtype=torch.float16) / scaling_factor
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            imgs = vae.decode(z).sample  # type: ignore[operator]
        out.append(denormalize_rgb(imgs.float().cpu()))
    return torch.cat(out, dim=0)


@torch.no_grad()
def _probe_delta_ratios(
    model: LoopedConvNeXtFM,
    z_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
) -> list[float]:
    """Probe actual relative state deltas across k=1..4 on representative ODE timesteps."""
    z0 = z_val[:16].to(device)
    y0 = y_val[:16].to(device)
    noise = torch.randn_like(z0)
    all_deltas: list[float] = []
    print("Probing per-loop state delta ratios ||h_k - h_{k-1}|| / ||h_{k-1}||:")
    for t_val in (0.05, 0.25, 0.50, 0.75, 0.95):
        t = torch.full((z0.shape[0],), t_val, device=device)
        z_t = (1.0 - t_val) * noise + t_val * z0
        cond = model.time_embed(t) + model.label_embed(y0)
        h0 = model.stage_prelude(z_t, cond=cond)
        lo = model.loop_engine(
            h0,
            num_loops=4,
            return_all_outputs=False,
            return_hidden_states=True,
            core_kwargs={"cond": cond, "grid_shape": (model.grid_size, model.grid_size), "causal": False},
        )
        prev = h0
        row = []
        for h_k in lo.hidden_states:
            r = float(compute_state_delta_ratio(prev, h_k).mean().item())
            row.append(r)
            all_deltas.append(r)
            prev = h_k
        print(f"  t={t_val:.2f}: " + " -> ".join(f"k={i+1}:{v:.4f}" for i, v in enumerate(row)))
    return all_deltas


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Adaptive Early-Exit Halting.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--num-steps", type=int, default=32)
    args = parser.parse_args()

    ckpt_path: Path
    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint)
    else:
        matches = sorted(
            glob.glob(str(REPO_ROOT / "outputs" / "phase3i_latent_convnext30m_flowers128" / "*" / "checkpoints" / "best.pt"))
        )
        if not matches:
            raise FileNotFoundError("Could not find Phase 3I best.pt checkpoint.")
        ckpt_path = Path(matches[-1])

    device = resolve_device("auto")
    out_dir = REPO_ROOT / "outputs" / "phase9_adaptive_halting"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = LoopedConvNeXtFM.from_config(cfg).to(device)
    state_key = "ema_state_dict" if ckpt.get("ema_state_dict") is not None else "model_state_dict"
    model.load_state_dict(ckpt[state_key])
    model.eval()

    cache = torch.load(REPO_ROOT / str(cfg["dataset"]["cache_path"]), map_location="cpu", weights_only=False)
    z_val = cache["val_latents"].float()
    y_val = cache["val_labels"].long()
    scaling = float(cache["scaling_factor"])

    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(str(cache["vae_model"]), torch_dtype=torch.float16).to(device).eval()
    teacher = FrozenDINOv2Teacher(img_size=224).to(device)
    sobel = SobelFilter().to(device)

    n_fid = min(int(args.num_samples), z_val.shape[0])
    real_ref_01 = _decode_latents(vae, z_val[:n_fid], scaling, device, batch_size=32)
    with torch.no_grad():
        real_edge = float(sobel(real_ref_01.to(device))[:, 2].mean().item())

    # Calibrate thresholds from actual model state-delta distribution
    deltas = _probe_delta_ratios(model, z_val, y_val, device)
    q25, q50, q75 = [float(np.quantile(deltas, q)) for q in (0.25, 0.50, 0.75)]
    thresholds = [round(q25, 4), round(q50, 4), round(q75, 4)]
    print(f"Calibrated adaptive thresholds (q25, q50, q75): {thresholds}")

    fid_labels = torch.arange(n_fid, device=device) % model.num_classes
    fid_noise = torch.randn(
        (n_fid, model.in_channels, model.image_size, model.image_size),
        generator=torch.Generator(device="cpu").manual_seed(2026),
    ).to(device)

    results: list[dict[str, Any]] = []
    # Fixed baselines: T=1, 2, 4
    for t_fixed in (1, 2, 4):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        chunks: list[torch.Tensor] = []
        for i in range(0, n_fid, 32):
            with amp_autocast(device, "float16"):
                zg = model.sample(
                    fid_labels[i : i + 32],
                    num_steps=args.num_steps,
                    num_loops=t_fixed,
                    cfg_scale=3.0,
                    sampler="heun",
                    noise=fid_noise[i : i + 32],
                )
            chunks.append(zg.float().cpu())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        imgs = _decode_latents(vae, torch.cat(chunks, dim=0), scaling, device)
        fid = compute_dinov2_fid(teacher, real_ref_01 * 2.0 - 1.0, imgs * 2.0 - 1.0, batch_size=32)
        with torch.no_grad():
            edge = float(sobel(imgs.to(device))[:, 2].mean().item())
        row = {
            "mode": "fixed",
            "label": f"Fixed T={t_fixed}",
            "mean_loops": float(t_fixed),
            "threshold": None,
            "dinov2_fid": float(fid),
            "sharpness_ratio": edge / max(real_edge, 1e-6),
            "latency_ms": float(lat_ms),
            "savings_pct": (1.0 - t_fixed / 4.0) * 100.0,
            "loop_profile": [float(t_fixed)] * args.num_steps,
        }
        results.append(row)
        print(f"  [{row['label']:14s}] FID={fid:.4f} | mean_T={t_fixed:.2f} | Sharp={row['sharpness_ratio']:.3f} | {lat_ms/1000:.2f}s")

    # Adaptive Early-Exit runs
    for thr in thresholds:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        chunks = []
        profiles = []
        mean_ts = []
        for i in range(0, n_fid, 32):
            with amp_autocast(device, "float16"):
                zg, st = model.sample_adaptive(
                    fid_labels[i : i + 32],
                    num_steps=args.num_steps,
                    max_loops=4,
                    min_loops=1,
                    halt_threshold=thr,
                    cfg_scale=3.0,
                    sampler="heun",
                    noise=fid_noise[i : i + 32],
                )
            chunks.append(zg.float().cpu())
            profiles.append(st["loop_profile"])
            mean_ts.append(st["mean_loops"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        imgs = _decode_latents(vae, torch.cat(chunks, dim=0), scaling, device)
        fid = compute_dinov2_fid(teacher, real_ref_01 * 2.0 - 1.0, imgs * 2.0 - 1.0, batch_size=32)
        with torch.no_grad():
            edge = float(sobel(imgs.to(device))[:, 2].mean().item())
        avg_prof = np.mean(np.array(profiles), axis=0).tolist()
        mean_t = float(np.mean(mean_ts))
        row = {
            "mode": "adaptive",
            "label": f"Adapt τ={thr:.3f}",
            "mean_loops": mean_t,
            "threshold": thr,
            "dinov2_fid": float(fid),
            "sharpness_ratio": edge / max(real_edge, 1e-6),
            "latency_ms": float(lat_ms),
            "savings_pct": (1.0 - mean_t / 4.0) * 100.0,
            "loop_profile": avg_prof,
        }
        results.append(row)
        print(f"  [{row['label']:14s}] FID={fid:.4f} | mean_T={mean_t:.2f} (-{row['savings_pct']:.1f}%) | Sharp={row['sharpness_ratio']:.3f} | {lat_ms/1000:.2f}s")

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2-panel benchmark figure
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    fig.patch.set_facecolor("white")

    fixed = [r for r in results if r["mode"] == "fixed"]
    adapt = [r for r in results if r["mode"] == "adaptive"]

    axes[0].plot(
        [r["mean_loops"] for r in fixed],
        [r["dinov2_fid"] for r in fixed],
        marker="s",
        linewidth=2.2,
        markersize=7,
        color="#64748b",
        label="Fixed T ∈ {1, 2, 4}",
    )
    axes[0].plot(
        [r["mean_loops"] for r in adapt],
        [r["dinov2_fid"] for r in adapt],
        marker="o",
        linewidth=2.4,
        markersize=8,
        color="#1d4ed8",
        label="Adaptive Early-Exit",
    )
    for r in results:
        axes[0].annotate(
            f"{r['label']}\n({r['dinov2_fid']:.3f})",
            (r["mean_loops"], r["dinov2_fid"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=7.3,
        )
    axes[0].set_title("DINOv2-FID ↓ vs. Mean Loop Depth", fontweight="bold")
    axes[0].set_xlabel("Mean Loops per ODE Step")
    axes[0].set_ylabel("Real Semantic DINOv2-FID ↓")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    t_axis = np.linspace(0.0, 1.0, args.num_steps)
    colors = ["#059669", "#2563eb", "#7c3aed"]
    for r, col in zip(adapt, colors):
        axes[1].plot(t_axis, r["loop_profile"], linewidth=2.1, color=col, label=f"{r['label']} (avg={r['mean_loops']:.2f})")
    axes[1].axhline(4.0, color="#94a3b8", linestyle="--", linewidth=1.0, label="Fixed T=4")
    axes[1].set_title("Allocated Loop Depth Across ODE Trajectory", fontweight="bold")
    axes[1].set_xlabel("ODE Timestep t (0 = noise → 1 = clean)")
    axes[1].set_ylabel("Executed Loops (k)")
    axes[1].set_ylim(0.8, 4.3)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle(
        f"Phase 9: Dynamic Adaptive Early-Exit Halting — Phase 3I LoopedConvNeXt-FM 28.1M (N={n_fid}, 32-step Heun)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig_path = REPO_ROOT / "docs" / "figures" / "phase9_adaptive_halting_benchmark.jpg"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, format="jpeg", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved benchmark figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
