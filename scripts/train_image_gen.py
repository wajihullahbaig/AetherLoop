"""Phase 3 Color Image Generation CLI: ImageLoop-DiT Training & Matched-FLOPs Benchmark.

Usage examples:
    python scripts/train_image_gen.py --config configs/phase3_image_loop_dit.yaml
    python scripts/train_image_gen.py --config configs/phase3_image_loop_dit.yaml --benchmark-flops
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import DeepSupervisionLoss  # noqa: E402
from src.data import (  # noqa: E402
    RGBImageGenDataset,
    compute_color_channel_stats,
    compute_feature_frechet_distance,
    denormalize_rgb,
)
from src.models import ImageLoopDiT, compute_flow_matching_targets  # noqa: E402
from src.utils import (  # noqa: E402
    ExperimentLogger,
    MetricsPlotter,
    NonFiniteGuard,
    amp_autocast,
    create_run_dir,
    get_peak_vram_mb,
    load_config,
    resolve_device,
    save_flops_matched_benchmark_plot,
    save_rgb_generation_panel,
    set_global_seed,
)

CIFAR10_CLASS_NAMES: tuple[str, ...] = (
    "airplane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """In-place exponential moving average update of model weights."""
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _compute_patch_seam_ratio(x: torch.Tensor, patch_size: int) -> float:
    """Gradient energy ratio ON vs. INSIDE patch boundaries (1.0 = seamless, >1.25 = blocky)."""
    if patch_size <= 1 or x.shape[-1] <= patch_size or x.shape[-2] <= patch_size:
        return 1.0
    xf = x.detach().float()
    dx = (xf[:, :, :, 1:] - xf[:, :, :, :-1]).abs()
    dy = (xf[:, :, 1:, :] - xf[:, :, :-1, :]).abs()
    bx = torch.zeros(dx.shape[-1], dtype=torch.bool, device=xf.device)
    bx[patch_size - 1 :: patch_size] = True
    by = torch.zeros(dy.shape[-2], dtype=torch.bool, device=xf.device)
    by[patch_size - 1 :: patch_size] = True
    border_e = 0.5 * (dx[:, :, :, bx].mean() + dy[:, :, by, :].mean())
    inner_e = 0.5 * (dx[:, :, :, ~bx].mean() + dy[:, :, ~by, :].mean())
    return float((border_e / inner_e.clamp(min=1e-6)).item())


def _sample_fm_targets(
    x_clean: torch.Tensor,
    use_logit_normal_t: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not use_logit_normal_t:
        return compute_flow_matching_targets(x_clean)
    t = torch.sigmoid(
        torch.randn(x_clean.shape[0], device=x_clean.device, dtype=torch.float32)
    ).clamp(1e-3, 1.0 - 1e-3)
    return compute_flow_matching_targets(x_clean, t=t)


def _extract_patch_features(images_01: torch.Tensor) -> torch.Tensor:
    """Extract compact 4x4 pooled RGB features ``[B, 48]`` for proxy Frechet Distance."""
    pooled = F.adaptive_avg_pool2d(images_01.detach().float(), output_size=(4, 4))
    return pooled.flatten(1)  # [B, 48]


@torch.no_grad()
def benchmark_matched_flops(
    model: ImageLoopDiT,
    real_images_01: torch.Tensor,
    device: torch.device,
    precision: str,
    cfg_scale: float = 2.0,
    configs: Sequence[tuple[int, int]] = ((40, 1), (20, 2), (10, 4)),
    num_eval_samples: int = 64,
    batch_size: int = 32,
) -> dict[str, dict[str, float]]:
    """Benchmark ``(num_steps S, num_loops T)`` pairs at matched inference FLOPs ``S * T``."""
    model.eval()
    real_feats = _extract_patch_features(real_images_01.to(device))
    results: dict[str, dict[str, float]] = {}

    for num_steps, num_loops in configs:
        label = f"S={num_steps}, T={num_loops}"
        gen_batches: list[torch.Tensor] = []
        latencies_ms: list[float] = []
        remaining = num_eval_samples
        offset = 0

        while remaining > 0:
            bs = min(batch_size, remaining)
            y = torch.arange(offset, offset + bs, device=device) % model.num_classes
            # Fixed deterministic initial noise per sample across configs for fair comparison.
            rng = torch.Generator(device="cpu").manual_seed(12345 + offset)
            init_noise = torch.randn(
                (bs, model.in_channels, model.image_size, model.image_size),
                generator=rng,
            ).to(device)

            _sync_cuda(device)
            t0 = time.perf_counter()
            with amp_autocast(device, precision):
                gen_m11 = model.sample(
                    y,
                    num_steps=num_steps,
                    num_loops=num_loops,
                    cfg_scale=cfg_scale,
                    noise=init_noise,
                )
            _sync_cuda(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            gen_batches.append(denormalize_rgb(gen_m11.float()))
            remaining -= bs
            offset += bs

        all_gen = torch.cat(gen_batches, dim=0)
        gen_feats = _extract_patch_features(all_gen)
        color_stats = compute_color_channel_stats(all_gen, real_images_01.to(device))
        proxy_fid = compute_feature_frechet_distance(real_feats, gen_feats)

        results[label] = {
            "num_steps": float(num_steps),
            "num_loops": float(num_loops),
            "proxy_fid": proxy_fid,
            "color_mean_l1": color_stats["color_mean_l1"],
            "color_std_l1": color_stats["color_std_l1"],
            "latency_ms": float(sum(latencies_ms) / max(len(latencies_ms), 1)),
        }

    return results


def train_image_loop_dit(
    config: dict[str, Any],
    *,
    run_flops_benchmark: bool = False,
    train_dataset_override: Any | None = None,
    val_dataset_override: Any | None = None,
) -> dict[str, Any]:
    """Train ``ImageLoopDiT`` with Flow-Matching Deep Supervision and EMA weights."""
    rep_cfg = config["reproducibility"]
    set_global_seed(
        seed=int(rep_cfg["seed"]),
        deterministic=bool(rep_cfg.get("deterministic", False)),
        benchmark=bool(rep_cfg.get("benchmark", True)),
    )

    comp_cfg = config["compute"]
    device = resolve_device(str(comp_cfg.get("device", "auto")))
    precision = str(comp_cfg.get("precision", "bfloat16"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    run_paths = create_run_dir(config)
    log_cfg = config["logging"]
    plotter = MetricsPlotter(
        plots_dir=run_paths.plots,
        dpi=int(log_cfg.get("plot_dpi", 150)),
        ema_alpha=float(log_cfg.get("ema_alpha", 0.2)),
    )

    train_ds = (
        train_dataset_override
        if train_dataset_override is not None
        else RGBImageGenDataset.from_config(config, split="train")
    )
    val_ds = (
        val_dataset_override
        if val_dataset_override is not None
        else RGBImageGenDataset.from_config(config, split="val")
    )
    ds_cfg = config["dataset"]
    batch_size = int(ds_cfg["batch_size"])
    num_workers = int(ds_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"

    train_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    prior_ch = getattr(train_ds, "prior_channels", 0)
    model = ImageLoopDiT.from_config(config, prior_channels=prior_ch).to(device)
    ema_model = copy.deepcopy(model).eval()
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    ds_loss_cfg = config["deep_supervision"]
    num_cfg = config["numerics"]
    criterion = DeepSupervisionLoss(
        loss_fn=nn.MSELoss(),
        schedule=ds_loss_cfg["schedule"],
        decay=float(ds_loss_cfg["decay"]),
        normalize=bool(ds_loss_cfg["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )

    tr_cfg = config["training"]
    epochs = int(tr_cfg["epochs"])
    ema_decay = float(tr_cfg.get("ema_decay", 0.995))
    num_inf_steps = int(tr_cfg.get("num_inference_steps", 20))
    cfg_scale = float(tr_cfg.get("cfg_scale", 2.0))
    sampler = str(tr_cfg.get("sampler", "euler"))
    use_logit_normal_t = bool(tr_cfg.get("use_logit_normal_t", False))
    warmup_steps = int(tr_cfg.get("warmup_steps", 0))
    save_samples_every = max(1, int(tr_cfg.get("save_samples_every_n_epochs", 2)))
    num_vis = int(tr_cfg.get("num_visual_samples", 16))

    base_lr = float(tr_cfg["lr"])
    min_lr = float(tr_cfg.get("min_lr", 1e-5))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    total_steps = max(1, epochs * len(train_loader))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = min_lr / max(base_lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    guard = NonFiniteGuard(
        max_consecutive_bad_steps=int(num_cfg.get("max_consecutive_non_finite_steps", 5)),
        raise_on_exceed=True,
    )
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler("cuda")
        if device.type == "cuda" and precision == "float16"
        else None
    )
    max_grad_norm = float(num_cfg.get("max_grad_norm", 1.0))
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 50)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 200)))

    # Fixed noise + labels so visual sample evolution across epochs is directly comparable.
    vis_labels = torch.arange(num_vis, device=device) % model.num_classes
    vis_noise = torch.randn(
        (num_vis, model.in_channels, model.image_size, model.image_size),
        generator=torch.Generator(device="cpu").manual_seed(int(rep_cfg["seed"]) + 7),
    ).to(device)
    class_names = CIFAR10_CLASS_NAMES if str(ds_cfg.get("source", "cifar10")) == "cifar10" else None

    # Cache a small real validation batch for proxy FID & color stats.
    real_val_chunks: list[torch.Tensor] = []
    for batch in val_loader:
        real_val_chunks.append(denormalize_rgb(batch["image"]))
        if sum(c.shape[0] for c in real_val_chunks) >= 256:
            break
    real_val_01 = torch.cat(real_val_chunks, dim=0)[:256]

    best_val_loss = float("inf")
    global_step = 0
    start_time = time.perf_counter()
    flops_summary: dict[str, dict[str, float]] = {}

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting Phase 3 ImageLoopDiT | T={model.default_num_loops} | "
            f"params={num_params:,} | device={device} | precision={precision} | "
            f"run_dir={run_paths.root}"
        )

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                global_step += 1
                step_t0 = time.perf_counter()

                x_clean = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                priors = batch["priors"].to(device, non_blocking=True) if "priors" in batch else None

                x_t, t, v_target = _sample_fm_targets(x_clean, use_logit_normal_t=use_logit_normal_t)

                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, precision):
                    out = model(x_t, t, labels, priors=priors, return_all_outputs=True)
                    ds_res = criterion(out.loop_velocities, v_target)
                    loss = ds_res.total_loss

                if not guard.check_loss(loss, context=f"step_{global_step}_fm_loss"):
                    continue

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                stepped, grad_health = guard.step_or_skip(
                    optimizer=optimizer,
                    model=model,
                    max_grad_norm=max_grad_norm,
                    core_module=model.core,
                    scaler=scaler,
                )
                if not stepped:
                    continue

                _update_ema(ema_model, model, decay=ema_decay)
                scheduler.step()
                _sync_cuda(device)
                step_dt = max(time.perf_counter() - step_t0, 1e-6)

                if global_step % log_every == 0 or global_step == 1 or global_step == total_steps:
                    elapsed = time.perf_counter() - start_time
                    eta = (elapsed / global_step) * max(total_steps - global_step, 0)
                    metrics: dict[str, Any] = {
                        "loss": float(loss.detach().item()),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": grad_health.total_norm,
                        "core_grad_norm": (
                            grad_health.core_norm if grad_health.core_norm is not None else 0.0
                        ),
                        "vram_mb": get_peak_vram_mb(device),
                        "samples_per_sec": float(x_clean.shape[0]) / step_dt,
                    }
                    metrics.update(ds_res.per_loop_losses)
                    logger.log_metrics(
                        step=global_step, epoch=epoch, split="train", metrics=metrics, eta_seconds=eta
                    )

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            # Validation flow-matching loss + color/FID proxy on EMA model
            ema_model.eval()
            val_loss_accum = 0.0
            val_loop_accum: dict[str, float] = {}
            num_val_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    x_clean = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    priors = (
                        batch["priors"].to(device, non_blocking=True) if "priors" in batch else None
                    )
                    x_t, t, v_target = compute_flow_matching_targets(x_clean)
                    with amp_autocast(device, precision):
                        out = ema_model(x_t, t, labels, priors=priors, return_all_outputs=True)
                        ds_res = criterion(out.loop_velocities, v_target)
                    val_loss_accum += float(ds_res.total_loss.item())
                    for k, v in ds_res.per_loop_losses.items():
                        val_loop_accum[k] = val_loop_accum.get(k, 0.0) + v
                    num_val_batches += 1

            denom = max(num_val_batches, 1)
            val_loss = val_loss_accum / denom
            val_metrics: dict[str, Any] = {
                "loss": val_loss,
                "vram_mb": get_peak_vram_mb(device),
            }
            for k, v in val_loop_accum.items():
                val_metrics[k] = v / denom

            # Periodically generate RGB samples + per-loop progression strips
            if epoch % save_samples_every == 0 or epoch == epochs or epoch == 1:
                with amp_autocast(device, precision):
                    gen_m11, loop_prog_m11 = ema_model.sample_with_loop_progression(
                        vis_labels,
                        num_steps=num_inf_steps,
                        cfg_scale=cfg_scale,
                        sampler=sampler,
                        noise=vis_noise,
                    )
                gen_01 = denormalize_rgb(gen_m11.float().cpu())
                loop_prog_01 = [denormalize_rgb(p.float().cpu()) for p in loop_prog_m11]

                color_stats = compute_color_channel_stats(gen_01, real_val_01)
                img_seam = _compute_patch_seam_ratio(gen_01, model.patch_size)
                proxy_fid = compute_feature_frechet_distance(
                    _extract_patch_features(real_val_01),
                    _extract_patch_features(gen_01),
                )
                val_metrics["proxy_fid"] = proxy_fid
                val_metrics["color_mean_l1"] = color_stats["color_mean_l1"]
                val_metrics["img_seam_ratio"] = img_seam

                save_rgb_generation_panel(
                    sample_grid_01=gen_01,
                    loop_progression_01=loop_prog_01,
                    output_path=run_paths.samples / f"epoch_{epoch:03d}.jpg",
                    labels=vis_labels.cpu().tolist(),
                    class_names=class_names,
                    dpi=int(log_cfg.get("plot_dpi", 150)),
                    title=(
                        f"Phase 3 ImageLoop-DiT (T={model.default_num_loops}) — "
                        f"Epoch {epoch} | Val Loss={val_loss:.4f} | Proxy FID={proxy_fid:.2f}"
                    ),
                )

            logger.log_metrics(step=global_step, epoch=epoch, split="val", metrics=val_metrics)

            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
                "val_loss": val_loss,
                "config": config,
            }
            torch.save(ckpt, run_paths.checkpoints / "last.pt")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(ckpt, run_paths.checkpoints / "best.pt")

            plotter.plot_all(logger.records)

        if run_flops_benchmark:
            logger.info("Running Milestone 3.4 matched-FLOPs benchmark (S*T = 40 core passes)...")
            flops_summary = benchmark_matched_flops(
                model=ema_model,
                real_images_01=real_val_01,
                device=device,
                precision=precision,
                cfg_scale=cfg_scale,
                configs=((40, 1), (20, 2), (10, 4)),
                num_eval_samples=min(128, real_val_01.shape[0]),
                batch_size=min(32, batch_size),
            )
            flops_plot_path = run_paths.plots / "flops_matched_benchmark.jpg"
            save_flops_matched_benchmark_plot(
                flops_summary,
                output_path=flops_plot_path,
                dpi=int(log_cfg.get("plot_dpi", 150)),
            )
            for lbl, stats in flops_summary.items():
                logger.info(
                    f"[FLOPs=40] {lbl:<12} | proxy_fid={stats['proxy_fid']:.2f} | "
                    f"color_mean_l1={stats['color_mean_l1']:.4f} | "
                    f"color_std_l1={stats['color_std_l1']:.4f} | "
                    f"latency={stats['latency_ms']:.1f} ms/batch"
                )

        peak_vram = get_peak_vram_mb(device)
        logger.info(
            f"Finished ImageLoopDiT | best_val_loss={best_val_loss:.4f} | "
            f"peak_vram_mb={peak_vram:.1f}"
        )

    return {
        "run_dir": str(run_paths.root),
        "num_params": num_params,
        "best_val_loss": best_val_loss,
        "peak_vram_mb": peak_vram,
        "flops_summary": flops_summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train & benchmark Phase 3 ImageLoop-DiT.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase3_image_loop_dit.yaml",
        help="Path to Phase 3 YAML config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dot-separated config override (repeatable).",
    )
    parser.add_argument(
        "--benchmark-flops",
        action="store_true",
        help="Run Milestone 3.4 matched-FLOPs (S steps x T loops) benchmark after training.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config, overrides=args.override)
    train_image_loop_dit(cfg, run_flops_benchmark=args.benchmark_flops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
