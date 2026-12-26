"""Train Phase 3B LoopedUNet-FM (multi-scale skips + time-gated classical priors) on RGB images.

Logs honest perceptual quality metrics alongside Flow-Matching loss:
  - ``sharpness_ratio``: Sobel gradient energy of generated images / real images
    (``1.00`` = matches real sharpness; ``<0.6`` = blurry; ``>1.3`` = noisy).
  - ``color_mean_l1`` / ``color_std_l1``: per-channel RGB distribution match.
  - ``prior_gate_edge_t0`` vs ``prior_gate_edge_t1``: verifies the time-gated
    classical prior opens Sobel/Laplacian edge gates as ``t -> 1``.
  - Side-by-side **Real vs. Generated** JPG strips every N epochs.

Usage:
    python scripts/train_unet_fm.py --config configs/phase3_looped_unet_cifar10.yaml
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import DeepSupervisionLoss  # noqa: E402
from src.data import (  # noqa: E402
    RGBImageGenDataset,
    compute_color_channel_stats,
    denormalize_rgb,
)
from src.models import IterativeUNetFM, LoopedUNetFM, compute_flow_matching_targets  # noqa: E402
from src.priors import (  # noqa: E402
    FrozenDINOv2Teacher,
    REPAProjectionLoss,
    SobelFilter,
    compute_dinov2_fid,
)
from src.utils import (  # noqa: E402
    ExperimentLogger,
    MetricsPlotter,
    NonFiniteGuard,
    amp_autocast,
    create_run_dir,
    get_peak_vram_mb,
    load_config,
    resolve_device,
    set_global_seed,
)

CIFAR10_CLASS_NAMES: tuple[str, ...] = (
    "airplane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _save_real_vs_gen_panel(
    real_01: torch.Tensor,
    gen_01: torch.Tensor,
    loop_prog_01: Sequence[torch.Tensor],
    class_names: Sequence[str],
    output_path: Path,
    title: str,
    dpi: int = 150,
) -> Path:
    """Save 3-row visual audit: Real | Generated | Loop progression (first sample)."""
    n = min(real_01.shape[0], gen_01.shape[0], 10)
    t_steps = len(loop_prog_01)
    fig = plt.figure(figsize=(15, 5.4))
    gs = fig.add_gridspec(3, max(n, t_steps + 1), hspace=0.35, wspace=0.10)

    for j in range(n):
        ax_r = fig.add_subplot(gs[0, j])
        ax_r.imshow(real_01[j].permute(1, 2, 0).clamp(0.0, 1.0).numpy())
        ax_r.set_title(class_names[j % len(class_names)], fontsize=8.5, fontweight="bold")
        ax_r.axis("off")
        if j == 0:
            ax_r.set_ylabel("Real", fontsize=9, fontweight="bold")

        ax_g = fig.add_subplot(gs[1, j])
        ax_g.imshow(gen_01[j].permute(1, 2, 0).clamp(0.0, 1.0).numpy())
        ax_g.axis("off")
        if j == 0:
            ax_g.set_ylabel("Gen", fontsize=9, fontweight="bold")

    # Bottom row: internal loop progression for sample 0 (airplane) and sample 1 (car)
    if t_steps > 0:
        col_cursor = 0
        for s_idx in (0, min(1, n - 1)):
            for k, prog in enumerate(loop_prog_01, start=1):
                if col_cursor >= max(n, t_steps + 1):
                    break
                ax_p = fig.add_subplot(gs[2, col_cursor])
                ax_p.imshow(prog[s_idx].permute(1, 2, 0).clamp(0.0, 1.0).numpy())
                ax_p.set_title(f"{class_names[s_idx]} k={k}", fontsize=7.5)
                ax_p.axis("off")
                col_cursor += 1
            col_cursor += 1

    # Row labels on left margin
    fig.text(0.008, 0.77, "REAL", rotation=90, va="center", fontsize=9.5, fontweight="bold", color="#1e293b")
    fig.text(0.008, 0.49, "GEN", rotation=90, va="center", fontsize=9.5, fontweight="bold", color="#1d4ed8")
    fig.text(0.008, 0.21, "LOOPS", rotation=90, va="center", fontsize=9.5, fontweight="bold", color="#b45309")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _measure_prior_edge_gates(model: LoopedUNetFM, device: torch.device) -> dict[str, float]:
    if model.prior_module is None:
        return {}
    with torch.no_grad():
        y0 = torch.zeros(1, dtype=torch.long, device=device)
        c_t0 = model.time_embed(torch.tensor([0.05], device=device)) + model.label_embed(y0)
        c_t1 = model.time_embed(torch.tensor([0.95], device=device)) + model.label_embed(y0)
        g0 = torch.sigmoid(model.prior_module.gate_mlp(c_t0))[0]
        g1 = torch.sigmoid(model.prior_module.gate_mlp(c_t1))[0]
        # Channels 7 (Sobel) and 8 (Laplacian)
        return {
            "prior_gate_edge_t0": float(g0[7:9].mean().item()),
            "prior_gate_edge_t1": float(g1[7:9].mean().item()),
        }


def train_looped_unet_fm(config: dict[str, Any]) -> dict[str, Any]:
    rep_cfg = config["reproducibility"]
    set_global_seed(
        seed=int(rep_cfg["seed"]),
        deterministic=bool(rep_cfg.get("deterministic", False)),
        benchmark=bool(rep_cfg.get("benchmark", True)),
    )
    comp_cfg = config["compute"]
    device = resolve_device(str(comp_cfg.get("device", "auto")))
    precision = str(comp_cfg.get("precision", "float16"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    run_paths = create_run_dir(config)
    log_cfg = config["logging"]
    plotter = MetricsPlotter(
        plots_dir=run_paths.plots,
        dpi=int(log_cfg.get("plot_dpi", 150)),
        ema_alpha=float(log_cfg.get("ema_alpha", 0.15)),
    )

    train_ds = RGBImageGenDataset.from_config(config, split="train")
    val_ds = RGBImageGenDataset.from_config(config, split="val")
    ds_cfg = config["dataset"]
    source_name = str(ds_cfg.get("source", "cifar10")).strip().lower()
    class_names: Sequence[str] = (
        CIFAR10_CLASS_NAMES if source_name == "cifar10" else tuple(f"cls_{c}" for c in range(10))
    )
    batch_size = int(ds_cfg["batch_size"])
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)

    # Grab 1 real image per class for side-by-side audit
    real_by_cls: dict[int, torch.Tensor] = {}
    real_sharp_batch: list[torch.Tensor] = []
    for i in range(min(len(val_ds), 512)):
        item = val_ds[i]
        img01 = denormalize_rgb(item["image"])
        lbl = int(item["label"].item())
        if lbl not in real_by_cls:
            real_by_cls[lbl] = img01
        if len(real_sharp_batch) < 128:
            real_sharp_batch.append(img01)
    real_panel_01 = torch.stack([real_by_cls.get(c, real_sharp_batch[0]) for c in range(10)])
    real_ref_01 = torch.stack(real_sharp_batch)

    sobel = SobelFilter().to(device)
    with torch.no_grad():
        real_edge_energy = float(sobel(real_ref_01.to(device))[:, 2].mean().item())

    arch = str(config.get("model", {}).get("arch", "looped_unet")).strip().lower()
    model_cls: Any = IterativeUNetFM if arch == "iterative_unet" else LoopedUNetFM
    model = model_cls.from_config(config).to(device)
    ema_model = copy.deepcopy(model).eval()
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Optional REPA / HASTE frozen DINOv2 semantic teacher (zero inference overhead!)
    repa_cfg = config.get("repa", {})
    use_repa = bool(repa_cfg.get("enabled", False)) and (arch == "iterative_unet")
    eval_cfg = config.get("evaluation", {})
    eval_dinov2_fid = bool(eval_cfg.get("dinov2_fid", False))
    repa_teacher: FrozenDINOv2Teacher | None = None
    repa_loss_fn: REPAProjectionLoss | None = None
    repa_base_coeff = float(repa_cfg.get("coeff", 0.5))
    repa_decay_after = float(repa_cfg.get("decay_after_frac", 0.65))
    repa_loop_idx = int(repa_cfg.get("loop_idx", 2))
    if use_repa or eval_dinov2_fid:
        repa_teacher = FrozenDINOv2Teacher(
            model_name=str(repa_cfg.get("teacher_model", "vit_small_patch14_dinov2.lvd142m")),
            img_size=int(repa_cfg.get("teacher_img_size", 224)),
        ).to(device)
    if use_repa and repa_teacher is not None:
        student_ch = int(config["model"].get("base_channels", 48)) * 4
        repa_loss_fn = REPAProjectionLoss(
            student_channels=student_ch,
            teacher_dim=repa_teacher.embed_dim,
        ).to(device)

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
    ema_decay = float(tr_cfg.get("ema_decay", 0.999))
    num_inf_steps = int(tr_cfg.get("num_inference_steps", 32))
    cfg_scale = float(tr_cfg.get("cfg_scale", 1.5))
    sampler = str(tr_cfg.get("sampler", "heun"))
    warmup_steps = int(tr_cfg.get("warmup_steps", 500))
    save_every = max(1, int(tr_cfg.get("save_samples_every_n_epochs", 5)))
    base_lr = float(tr_cfg["lr"])
    min_lr = float(tr_cfg.get("min_lr", 1e-5))

    opt_params = list(model.parameters()) + (list(repa_loss_fn.parameters()) if repa_loss_fn is not None else [])
    optimizer = torch.optim.AdamW(opt_params, lr=base_lr, weight_decay=float(tr_cfg["weight_decay"]))
    total_steps = max(1, epochs * len(train_loader))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = min_lr / max(base_lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    guard = NonFiniteGuard(max_consecutive_bad_steps=int(num_cfg.get("max_consecutive_non_finite_steps", 5)))
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler("cuda") if device.type == "cuda" and precision == "float16" else None
    )
    max_grad_norm = float(num_cfg.get("max_grad_norm", 1.0))
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 100)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 400)))

    vis_labels = torch.arange(10, device=device) % model.num_classes
    vis_noise = torch.randn(
        (10, model.in_channels, model.image_size, model.image_size),
        generator=torch.Generator(device="cpu").manual_seed(int(rep_cfg["seed"]) + 17),
    ).to(device)

    best_val_loss = float("inf")
    global_step = 0
    start_time = time.perf_counter()

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting {arch} | T={model.default_num_loops} | params={num_params:,} | "
            f"priors={model.use_time_gated_priors} | repa={use_repa} | device={device} | "
            f"precision={precision} | run_dir={run_paths.root}"
        )

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                global_step += 1
                step_t0 = time.perf_counter()
                x_clean = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                x_t, t, v_tgt = compute_flow_matching_targets(x_clean)

                optimizer.zero_grad(set_to_none=True)
                repa_val = 0.0
                active_repa_coeff = 0.0
                if use_repa and repa_teacher is not None and repa_loss_fn is not None:
                    frac = float(global_step) / float(total_steps)
                    if frac <= repa_decay_after:
                        active_repa_coeff = repa_base_coeff
                    else:
                        rem = max(1e-6, 1.0 - repa_decay_after)
                        active_repa_coeff = repa_base_coeff * max(0.0, 1.0 - (frac - repa_decay_after) / rem)

                with amp_autocast(device, precision):
                    if active_repa_coeff > 0.0 and repa_teacher is not None and repa_loss_fn is not None:
                        out = model(
                            x_t,
                            t,
                            labels,
                            return_all_outputs=True,
                            return_repa_feat=True,
                            repa_loop_idx=repa_loop_idx,
                        )
                        ds_res = criterion(out.loop_velocities, v_tgt)
                        assert out.repa_features is not None
                        with torch.no_grad():
                            t_grid = repa_teacher.extract_patch_grid(
                                x_clean, target_grid=tuple(out.repa_features.shape[2:])
                            )
                        repa_l = repa_loss_fn(out.repa_features, t_grid)
                        loss = ds_res.total_loss + active_repa_coeff * repa_l
                        repa_val = float(repa_l.detach().item())
                    else:
                        out = model(x_t, t, labels, return_all_outputs=True)
                        ds_res = criterion(out.loop_velocities, v_tgt)
                        loss = ds_res.total_loss

                if not guard.check_loss(loss, context=f"step_{global_step}_unet_loss"):
                    continue

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                stepped, gh = guard.step_or_skip(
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
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_dt = max(time.perf_counter() - step_t0, 1e-6)

                if global_step == 1 or global_step % log_every == 0 or global_step == total_steps:
                    elapsed = time.perf_counter() - start_time
                    eta = (elapsed / global_step) * max(total_steps - global_step, 0)
                    metrics: dict[str, Any] = {
                        "loss": float(loss.detach().item()),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": gh.total_norm,
                        "core_grad_norm": float(gh.core_norm or 0.0),
                        "vram_mb": get_peak_vram_mb(device),
                        "samples_per_sec": float(x_clean.shape[0]) / step_dt,
                    }
                    metrics.update(ds_res.per_loop_losses)
                    if use_repa:
                        metrics["repa_loss"] = repa_val
                        metrics["repa_coeff"] = active_repa_coeff
                    logger.log_metrics(step=global_step, epoch=epoch, split="train", metrics=metrics, eta_seconds=eta)

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            # Validation on EMA model
            ema_model.eval()
            val_loss_acc = 0.0
            val_loops: dict[str, float] = {}
            n_val = 0
            with torch.no_grad():
                for batch in val_loader:
                    x_clean = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    x_t, t, v_tgt = compute_flow_matching_targets(x_clean)
                    with amp_autocast(device, precision):
                        out = ema_model(x_t, t, labels, return_all_outputs=True)
                        ds_res = criterion(out.loop_velocities, v_tgt)
                    val_loss_acc += float(ds_res.total_loss.item())
                    for k, v in ds_res.per_loop_losses.items():
                        val_loops[k] = val_loops.get(k, 0.0) + v
                    n_val += 1

            denom = max(n_val, 1)
            val_loss = val_loss_acc / denom
            val_metrics: dict[str, Any] = {
                "loss": val_loss,
                "vram_mb": get_peak_vram_mb(device),
            }
            for k, v in val_loops.items():
                val_metrics[k] = v / denom
            val_metrics.update(_measure_prior_edge_gates(ema_model, device))

            if epoch == 1 or epoch % save_every == 0 or epoch == epochs:
                with amp_autocast(device, precision):
                    gen_m11, loop_prog = ema_model.sample_with_loop_progression(
                        vis_labels, num_steps=num_inf_steps, cfg_scale=cfg_scale, sampler=sampler, noise=vis_noise
                    )
                gen_01 = denormalize_rgb(gen_m11.float().cpu())
                prog_01 = [denormalize_rgb(p.float().cpu()) for p in loop_prog]
                c_stats = compute_color_channel_stats(gen_01, real_ref_01)
                with torch.no_grad():
                    gen_edge = float(sobel(gen_01.to(device))[:, 2].mean().item())
                sharp_ratio = gen_edge / max(real_edge_energy, 1e-6)
                val_metrics["sharpness_ratio"] = sharp_ratio
                val_metrics["color_mean_l1"] = c_stats["color_mean_l1"]
                val_metrics["color_std_l1"] = c_stats["color_std_l1"]
                if repa_teacher is not None:
                    real_m11_sub = real_ref_01[: min(64, real_ref_01.shape[0])] * 2.0 - 1.0
                    val_metrics["dinov2_fid"] = compute_dinov2_fid(
                        repa_teacher, real_m11_sub, gen_m11.float().cpu(), batch_size=32
                    )

                _save_real_vs_gen_panel(
                    real_01=real_panel_01,
                    gen_01=gen_01,
                    loop_prog_01=prog_01,
                    class_names=class_names,
                    output_path=run_paths.samples / f"epoch_{epoch:03d}.jpg",
                    title=(
                        f"{arch} ({source_name} {model.image_size}px, T={model.default_num_loops}, "
                        f"REPA={use_repa}) — Epoch {epoch} | Val={val_loss:.4f} | Sharp={sharp_ratio:.2f}"
                    ),
                    dpi=int(log_cfg.get("plot_dpi", 150)),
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
        logger.info(
            f"Finished {arch} (REPA={use_repa}) | best_val_loss={best_val_loss:.4f} | "
            f"peak_vram_mb={get_peak_vram_mb(device):.1f}"
        )
    return {"run_dir": str(run_paths.root), "best_val_loss": best_val_loss, "num_params": num_params}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train LoopedUNet-FM with time-gated classical priors.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase3_looped_unet_cifar10.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    train_looped_unet_fm(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
