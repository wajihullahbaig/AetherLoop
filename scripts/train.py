"""Unified CLI training & benchmarking entry point for Project AetherLoop.

Usage examples:
    python scripts/train.py --config configs/phase1_vision_igsl.yaml
    python scripts/train.py --config configs/phase1_vision_igsl.yaml --override model.num_loops=1
    python scripts/train.py --config configs/phase1_vision_igsl.yaml --benchmark-loops 1,4
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import DeepSupervisionLoss  # noqa: E402
from src.data import (  # noqa: E402
    RealImageWarpDataset,
    SyntheticWarpDataset,
    compute_warp_epe,
    compute_warped_mask_iou,
)
from src.models import VisionIGSL  # noqa: E402
from src.utils import (  # noqa: E402
    ExperimentLogger,
    MetricsPlotter,
    NonFiniteGuard,
    amp_autocast,
    create_run_dir,
    get_peak_vram_mb,
    load_config,
    resolve_device,
    save_benchmark_comparison_plot,
    save_warp_progression_strip,
    set_global_seed,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _evaluate_phase1(
    model: VisionIGSL,
    val_loader: DataLoader[dict[str, torch.Tensor]],
    flow_criterion: DeepSupervisionLoss,
    image_criterion: DeepSupervisionLoss,
    flow_weight: float,
    image_weight: float,
    device: torch.device,
    precision: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run validation epoch and return averaged metrics plus a visual sample batch."""
    model.eval()
    total_loss = 0.0
    total_epe = 0.0
    total_iou = 0.0
    per_loop_accum: dict[str, float] = {}
    num_batches = 0
    total_latency_ms = 0.0
    vis_bundle: dict[str, Any] = {}

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            warped_img = batch["warped_image"].to(device, non_blocking=True)
            clean_img = batch["clean_image"].to(device, non_blocking=True)
            gt_flow = batch["gt_flow"].to(device, non_blocking=True)
            clean_mask = batch["clean_mask"].to(device, non_blocking=True)
            warped_mask = batch["warped_mask"].to(device, non_blocking=True)

            _sync_cuda(device)
            t0 = time.perf_counter()
            with amp_autocast(device, precision):
                out = model(warped_img, return_all_outputs=True)
                flow_res = flow_criterion(out.loop_flows, gt_flow)
                img_res = image_criterion(out.loop_warped, clean_img)
                loss = flow_weight * flow_res.total_loss + image_weight * img_res.total_loss
            _sync_cuda(device)
            total_latency_ms += (time.perf_counter() - t0) * 1000.0

            epe = compute_warp_epe(out.final_flow.float(), gt_flow.float())
            iou = compute_warped_mask_iou(
                warped_mask.float(), out.final_flow.float(), clean_mask.float()
            )

            total_loss += float(loss.detach().item())
            total_epe += float(epe.item())
            total_iou += float(iou.item())

            for k, v in flow_res.per_loop_losses.items():
                per_loop_accum[k] = per_loop_accum.get(k, 0.0) + v

            if batch_idx == 0:
                vis_bundle = {
                    "warped_images": warped_img.detach().cpu(),
                    "loop_warped": [w.detach().cpu() for w in out.loop_warped],
                    "clean_images": clean_img.detach().cpu(),
                }
            num_batches += 1

    denom = max(num_batches, 1)
    metrics: dict[str, float] = {
        "loss": total_loss / denom,
        "val_epe": total_epe / denom,
        "val_iou": total_iou / denom,
        "val_latency_ms": total_latency_ms / denom,
    }
    for k, v in per_loop_accum.items():
        metrics[k] = v / denom
    return metrics, vis_bundle


def train_phase1_vision(config: dict[str, Any]) -> dict[str, Any]:
    """Train and evaluate Phase 1 ``VisionIGSL`` from a resolved YAML config.

    Returns:
        Summary dictionary with run directory, best val EPE/IoU, peak VRAM,
        validation latency, parameter count, and loop depth ``T``.
    """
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

    ds_cfg = config["dataset"]
    ds_source = str(ds_cfg.get("source", "synthetic")).strip().lower()
    if ds_source == "synthetic":
        train_ds: Any = SyntheticWarpDataset.from_config(config, split="train")
        val_ds: Any = SyntheticWarpDataset.from_config(config, split="val")
    else:
        train_ds = RealImageWarpDataset.from_config(config, split="train")
        val_ds = RealImageWarpDataset.from_config(config, split="val")

    batch_size = int(ds_cfg["batch_size"])
    num_workers = int(ds_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"

    train_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = VisionIGSL.from_config(config).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_loops = int(config["model"]["num_loops"])

    ds_loss_cfg = config["deep_supervision"]
    num_cfg = config["numerics"]
    flow_criterion = DeepSupervisionLoss(
        loss_fn=compute_warp_epe,
        schedule=ds_loss_cfg["schedule"],
        decay=float(ds_loss_cfg["decay"]),
        normalize=bool(ds_loss_cfg["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )
    image_criterion = DeepSupervisionLoss(
        loss_fn=nn.L1Loss(),
        schedule=ds_loss_cfg["schedule"],
        decay=float(ds_loss_cfg["decay"]),
        normalize=bool(ds_loss_cfg["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )

    tr_cfg = config["training"]
    epochs = int(tr_cfg["epochs"])
    flow_weight = float(tr_cfg["flow_loss_weight"])
    image_weight = float(tr_cfg["image_loss_weight"])
    save_samples_every = max(1, int(tr_cfg.get("save_samples_every_n_epochs", 2)))
    num_visual_samples = int(tr_cfg.get("num_visual_samples", 4))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=float(tr_cfg.get("min_lr", 1e-5)),
    )
    guard = NonFiniteGuard(
        max_consecutive_bad_steps=int(num_cfg.get("max_consecutive_non_finite_steps", 5)),
        raise_on_exceed=True,
    )
    max_grad_norm = float(num_cfg.get("max_grad_norm", 1.0))
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 20)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 100)))

    best_val_epe = float("inf")
    best_val_iou = 0.0
    last_val_latency_ms = 0.0
    global_step = 0
    start_time = time.perf_counter()

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting Phase 1 VisionIGSL | T={num_loops} | params={num_params:,} | "
            f"device={device} | precision={precision} | run_dir={run_paths.root}"
        )

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                global_step += 1
                step_t0 = time.perf_counter()

                warped_img = batch["warped_image"].to(device, non_blocking=True)
                clean_img = batch["clean_image"].to(device, non_blocking=True)
                gt_flow = batch["gt_flow"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, precision):
                    out = model(warped_img, return_all_outputs=True)
                    flow_res = flow_criterion(out.loop_flows, gt_flow)
                    img_res = image_criterion(out.loop_warped, clean_img)
                    loss = flow_weight * flow_res.total_loss + image_weight * img_res.total_loss

                if not guard.check_loss(loss, context=f"step_{global_step}_loss"):
                    logger.warning(f"Skipping step {global_step}: non-finite loss detected.")
                    continue

                loss.backward()
                stepped, grad_health = guard.step_or_skip(
                    optimizer=optimizer,
                    model=model,
                    max_grad_norm=max_grad_norm,
                    core_module=model.core,
                )
                if not stepped:
                    logger.warning(
                        f"Skipping step {global_step}: non-finite gradients in {grad_health.bad_params[:3]}."
                    )
                    continue

                scheduler.step()
                _sync_cuda(device)
                step_dt = max(time.perf_counter() - step_t0, 1e-6)
                samples_per_sec = float(warped_img.shape[0]) / step_dt

                if global_step % log_every == 0 or global_step == 1 or global_step == total_steps:
                    elapsed = time.perf_counter() - start_time
                    eta = (elapsed / global_step) * max(total_steps - global_step, 0)
                    epe = compute_warp_epe(out.final_flow.detach().float(), gt_flow.float())
                    train_metrics: dict[str, Any] = {
                        "loss": float(loss.detach().item()),
                        "train_epe": float(epe.item()),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": grad_health.total_norm,
                        "core_grad_norm": (
                            grad_health.core_norm if grad_health.core_norm is not None else 0.0
                        ),
                        "vram_mb": get_peak_vram_mb(device),
                        "samples_per_sec": samples_per_sec,
                    }
                    train_metrics.update(flow_res.per_loop_losses)
                    logger.log_metrics(
                        step=global_step,
                        epoch=epoch,
                        split="train",
                        metrics=train_metrics,
                        eta_seconds=eta,
                    )

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            # End-of-epoch validation
            val_metrics, vis_bundle = _evaluate_phase1(
                model=model,
                val_loader=val_loader,
                flow_criterion=flow_criterion,
                image_criterion=image_criterion,
                flow_weight=flow_weight,
                image_weight=image_weight,
                device=device,
                precision=precision,
            )
            last_val_latency_ms = val_metrics["val_latency_ms"]
            val_metrics["vram_mb"] = get_peak_vram_mb(device)
            logger.log_metrics(
                step=global_step,
                epoch=epoch,
                split="val",
                metrics=val_metrics,
            )

            # Checkpointing (last + best)
            ckpt_payload = {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_epe": val_metrics["val_epe"],
                "val_iou": val_metrics["val_iou"],
                "config": config,
            }
            torch.save(ckpt_payload, run_paths.checkpoints / "last.pt")
            if val_metrics["val_epe"] < best_val_epe:
                best_val_epe = val_metrics["val_epe"]
                best_val_iou = val_metrics["val_iou"]
                torch.save(ckpt_payload, run_paths.checkpoints / "best.pt")

            # Periodic qualitative JPG strips (progressive grid straightening)
            if vis_bundle and (epoch % save_samples_every == 0 or epoch == epochs or epoch == 1):
                save_warp_progression_strip(
                    warped_images=vis_bundle["warped_images"],
                    loop_warped=vis_bundle["loop_warped"],
                    clean_images=vis_bundle["clean_images"],
                    output_path=run_paths.samples / f"epoch_{epoch:03d}.jpg",
                    max_samples=num_visual_samples,
                    dpi=int(log_cfg.get("plot_dpi", 150)),
                    title=f"Phase 1 Vision IGSL (T={num_loops}) — Epoch {epoch}",
                )

            plotter.plot_all(logger.records)

        peak_vram = get_peak_vram_mb(device)
        logger.info(
            f"Finished T={num_loops} | best_val_epe={best_val_epe:.4f} | "
            f"best_val_iou={best_val_iou:.4f} | peak_vram_mb={peak_vram:.1f} | "
            f"val_latency_ms={last_val_latency_ms:.2f}"
        )

    return {
        "run_dir": str(run_paths.root),
        "num_loops": num_loops,
        "num_params": num_params,
        "val_epe": best_val_epe,
        "val_iou": best_val_iou,
        "peak_vram_mb": peak_vram,
        "latency_ms": last_val_latency_ms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train & benchmark AetherLoop models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase1_vision_igsl.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dot-separated config override (repeatable, e.g. --override model.num_loops=1).",
    )
    parser.add_argument(
        "--benchmark-loops",
        type=str,
        default=None,
        help="Comma-separated loop depths to benchmark sequentially (e.g. '1,4').",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    base_cfg = load_config(args.config, overrides=args.override)

    if args.benchmark_loops:
        loop_counts = [int(tok.strip()) for tok in args.benchmark_loops.split(",") if tok.strip()]
        summaries: dict[str, dict[str, Any]] = {}
        for t_val in loop_counts:
            run_cfg = copy.deepcopy(base_cfg)
            run_cfg["model"]["num_loops"] = t_val
            run_cfg["experiment"]["run_name"] = f"benchmark_t{t_val}"
            summaries[f"T={t_val}"] = train_phase1_vision(run_cfg)

        out_root = Path(str(base_cfg["experiment"]["output_root"]))
        phase = str(base_cfg["experiment"]["phase"])
        comp_path = (
            out_root
            / phase
            / f"comparison_{'_'.join(f'T{t}' for t in loop_counts)}.jpg"
        )
        save_benchmark_comparison_plot(
            summaries,
            output_path=comp_path,
            dpi=int(base_cfg["logging"].get("plot_dpi", 150)),
        )
        print("\n=== Benchmark Summary ===")
        for label, s in summaries.items():
            print(
                f"{label:<6} | params={s['num_params']:,} | val_epe={s['val_epe']:.4f} | "
                f"val_iou={s['val_iou']:.4f} | peak_vram={s['peak_vram_mb']:.1f} MB | "
                f"latency={s['latency_ms']:.2f} ms/batch"
            )
        print(f"Saved comparison plot: {comp_path}")
        return 0

    train_phase1_vision(base_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
