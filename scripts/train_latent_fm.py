"""Phase 3F: Latent-Space IterativeUNet-FM Trainer (Frozen SD-VAE Latents).

Trains our full-network weight-tied ``IterativeUNet-FM`` directly on cached
``stabilityai/sd-vae-ft-mse`` latents (``16x16x4`` for ``128x128`` RGB),
decoding periodic validation strips back into crisp 128x128 images and
measuring real semantic ``DINOv2-FID`` and ``sharpness_ratio``.

Usage:
    python scripts/cache_vae_latents.py --dataset flowers102 --image-size 128
    python scripts/train_latent_fm.py --config configs/phase3f_latent_flowers128.yaml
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
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import DeepSupervisionLoss  # noqa: E402
from src.data import compute_color_channel_stats, denormalize_rgb  # noqa: E402
from src.models import (  # noqa: E402
    ImageLoopDiT,
    IterativeUNetFM,
    LoopedConvNeXtFM,
    compute_flow_matching_targets,
)
from src.priors import FrozenDINOv2Teacher, SobelFilter, compute_dinov2_fid  # noqa: E402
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


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _sample_fm_logit_normal(
    z_clean: torch.Tensor,
    use_logit_normal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not use_logit_normal:
        return compute_flow_matching_targets(z_clean)
    b = z_clean.shape[0]
    t = torch.sigmoid(torch.randn(b, device=z_clean.device, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
    return compute_flow_matching_targets(z_clean, t=t)


@torch.no_grad()
def _decode_latents(
    vae: nn.Module,
    latents: torch.Tensor,
    scaling_factor: float,
    device: torch.device,
    batch_size: int = 16,
) -> torch.Tensor:
    """Decode scaled VAE latents ``[N, 4, H', W']`` back to RGB ``[N, 3, H, W]`` in ``[0, 1]``."""
    out: list[torch.Tensor] = []
    for i in range(0, latents.shape[0], batch_size):
        z = (latents[i : i + batch_size].to(device, dtype=torch.float16) / scaling_factor)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            imgs_m11 = vae.decode(z).sample  # type: ignore[operator]
        out.append(denormalize_rgb(imgs_m11.float().cpu()))
    return torch.cat(out, dim=0)


def _save_real_vs_gen_panel(
    real_01: torch.Tensor,
    gen_01: torch.Tensor,
    loop_prog_01: Sequence[torch.Tensor],
    output_path: Path,
    title: str,
    dpi: int = 150,
) -> Path:
    n = min(real_01.shape[0], gen_01.shape[0], 10)
    t_steps = len(loop_prog_01)
    fig = plt.figure(figsize=(15.5, 5.6))
    gs = fig.add_gridspec(3, max(n, t_steps + 1), hspace=0.32, wspace=0.08)

    for j in range(n):
        ax_r = fig.add_subplot(gs[0, j])
        ax_r.imshow(real_01[j].permute(1, 2, 0).clamp(0.0, 1.0).numpy())
        ax_r.set_title(f"cls_{j}", fontsize=8.5, fontweight="bold")
        ax_r.axis("off")

        ax_g = fig.add_subplot(gs[1, j])
        ax_g.imshow(gen_01[j].permute(1, 2, 0).clamp(0.0, 1.0).numpy())
        ax_g.axis("off")

    if t_steps > 0:
        col_cursor = 0
        for s_idx in (0, min(1, n - 1)):
            for k, prog in enumerate(loop_prog_01, start=1):
                if col_cursor >= max(n, t_steps + 1):
                    break
                ax_p = fig.add_subplot(gs[2, col_cursor])
                ax_p.imshow(prog[s_idx].permute(1, 2, 0).clamp(0.0, 1.0).numpy())
                ax_p.set_title(f"cls_{s_idx} k={k}", fontsize=7.5)
                ax_p.axis("off")
                col_cursor += 1
            col_cursor += 1

    fig.text(0.006, 0.77, "REAL", rotation=90, va="center", fontsize=9.5, fontweight="bold", color="#1e293b")
    fig.text(0.006, 0.49, "GEN", rotation=90, va="center", fontsize=9.5, fontweight="bold", color="#1d4ed8")
    fig.text(0.006, 0.21, "LOOPS", rotation=90, va="center", fontsize=9.5, fontweight="bold", color="#b45309")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def train_latent_fm(
    config: dict[str, Any],
    *,
    resume_path: Path | None = None,
) -> dict[str, Any]:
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

    ds_cfg = config["dataset"]
    cache_path = REPO_ROOT / str(ds_cfg["cache_path"])
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Latent cache not found at {cache_path}. "
            f"Run: python scripts/cache_vae_latents.py --dataset flowers102 --image-size 128"
        )
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    z_train = cache["train_latents"].float()
    y_train = cache["train_labels"].long()
    z_val = cache["val_latents"].float()
    y_val = cache["val_labels"].long()
    real_panel_01 = cache["real_panel_01"].float()
    scaling_factor = float(cache["scaling_factor"])
    vae_model_id = str(cache["vae_model"])

    batch_size = int(ds_cfg["batch_size"])
    train_loader = DataLoader(TensorDataset(z_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(z_val, y_val), batch_size=batch_size, shuffle=False)

    # Load frozen VAE decoder strictly for visual panel decoding & metric eval
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(vae_model_id, torch_dtype=torch.float16).to(device).eval()
    for p in vae.parameters():
        p.requires_grad = False

    # Decode a 64-image real reference slice for sharpness & DINOv2-FID
    real_ref_01 = _decode_latents(vae, z_val[:128], scaling_factor, device, batch_size=32)
    sobel = SobelFilter().to(device)
    with torch.no_grad():
        real_edge_energy = float(sobel(real_ref_01.to(device))[:, 2].mean().item())

    arch = str(config.get("model", {}).get("arch", "iterative_unet")).strip().lower()
    if arch == "dit":
        model: Any = ImageLoopDiT.from_config(config).to(device)
    elif arch == "convnext":
        model = LoopedConvNeXtFM.from_config(config).to(device)
    else:
        model = IterativeUNetFM.from_config(config).to(device)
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
    ema_decay = float(tr_cfg.get("ema_decay", 0.998))
    num_inf_steps = int(tr_cfg.get("num_inference_steps", 32))
    cfg_scale = float(tr_cfg.get("cfg_scale", 3.0))
    sampler = str(tr_cfg.get("sampler", "heun"))
    use_logit_normal = bool(tr_cfg.get("use_logit_normal_t", True))
    warmup_steps = int(tr_cfg.get("warmup_steps", 400))
    save_every = max(1, int(tr_cfg.get("save_samples_every_n_epochs", 25)))
    base_lr = float(tr_cfg["lr"])
    min_lr = float(tr_cfg.get("min_lr", 1e-5))

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=float(tr_cfg["weight_decay"]))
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
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 200)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 1000)))

    vis_labels = torch.arange(10, device=device) % model.num_classes
    vis_noise = torch.randn(
        (10, model.in_channels, model.image_size, model.image_size),
        generator=torch.Generator(device="cpu").manual_seed(int(rep_cfg["seed"]) + 17),
    ).to(device)

    best_val_loss = float("inf")
    global_step = 0
    start_epoch = 1
    latent_noise_aug = float(ds_cfg.get("latent_noise_aug", 0.0))
    start_time = time.perf_counter()

    with ExperimentLogger(run_paths, console=True) as logger:
        if resume_path is not None:
            if not resume_path.is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
            r_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(r_ckpt["model_state_dict"])
            if r_ckpt.get("ema_state_dict") is not None:
                ema_model.load_state_dict(r_ckpt["ema_state_dict"])
            if r_ckpt.get("optimizer_state_dict") is not None:
                optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
            if r_ckpt.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(r_ckpt["scheduler_state_dict"])
            if scaler is not None and r_ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(r_ckpt["scaler_state_dict"])
            start_epoch = int(r_ckpt.get("epoch", 0)) + 1
            global_step = int(r_ckpt.get("global_step", 0))
            best_val_loss = float(r_ckpt.get("best_val_loss", r_ckpt.get("val_loss", float("inf"))))
            logger.info(
                f"Resumed from {resume_path} at epoch={start_epoch} (global_step={global_step}, best_val={best_val_loss:.4f})"
            )

        logger.info(
            f"Starting Latent {arch} | cache={cache_path.name} ({z_train.shape[0]} train) | "
            f"latent={model.in_channels}x{model.image_size}x{model.image_size} | T={model.default_num_loops} | "
            f"params={num_params:,} | noise_aug={latent_noise_aug} | epochs={start_epoch}..{epochs} ({total_steps:,} steps) | device={device}"
        )

        for epoch in range(start_epoch, epochs + 1):
            model.train()
            for z_clean, labels in train_loader:
                global_step += 1
                step_t0 = time.perf_counter()
                z_clean = z_clean.to(device, non_blocking=True)
                if latent_noise_aug > 0.0:
                    z_clean = z_clean + latent_noise_aug * torch.randn_like(z_clean)
                labels = labels.to(device, non_blocking=True)
                z_t, t, v_tgt = _sample_fm_logit_normal(z_clean, use_logit_normal=use_logit_normal)

                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, precision):
                    out = model(z_t, t, labels, return_all_outputs=True)
                    ds_res = criterion(out.loop_velocities, v_tgt)
                    loss = ds_res.total_loss

                if not guard.check_loss(loss, context=f"step_{global_step}_latent_loss"):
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
                        "samples_per_sec": float(z_clean.shape[0]) / step_dt,
                    }
                    metrics.update(ds_res.per_loop_losses)
                    logger.log_metrics(step=global_step, epoch=epoch, split="train", metrics=metrics, eta_seconds=eta)

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            # Evaluate every 5 epochs + epoch 1 + final epoch (keeps training blazingly fast)
            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                ema_model.eval()
                val_loss_acc = 0.0
                val_loops: dict[str, float] = {}
                n_val = 0
                with torch.no_grad():
                    for z_clean, labels in val_loader:
                        z_clean = z_clean.to(device, non_blocking=True)
                        labels = labels.to(device, non_blocking=True)
                        # Fixed uniform val loss for consistent apples-to-apples checkpointing
                        z_t, t, v_tgt = compute_flow_matching_targets(z_clean)
                        with amp_autocast(device, precision):
                            out = ema_model(z_t, t, labels, return_all_outputs=True)
                            ds_res = criterion(out.loop_velocities, v_tgt)
                        val_loss_acc += float(ds_res.total_loss.item())
                        for k, v in ds_res.per_loop_losses.items():
                            val_loops[k] = val_loops.get(k, 0.0) + v
                        n_val += 1

                denom = max(n_val, 1)
                val_loss = val_loss_acc / denom
                val_metrics: dict[str, Any] = {"loss": val_loss, "vram_mb": get_peak_vram_mb(device)}
                for k, v in val_loops.items():
                    val_metrics[k] = v / denom

                if epoch == 1 or epoch % save_every == 0 or epoch == epochs:
                    with amp_autocast(device, precision):
                        gen_z, loop_prog_z = ema_model.sample_with_loop_progression(
                            vis_labels, num_steps=num_inf_steps, cfg_scale=cfg_scale, sampler=sampler, noise=vis_noise
                        )
                    gen_01 = _decode_latents(vae, gen_z.float(), scaling_factor, device)
                    prog_01 = [_decode_latents(vae, lz.float(), scaling_factor, device) for lz in loop_prog_z]
                    c_stats = compute_color_channel_stats(gen_01, real_ref_01)
                    with torch.no_grad():
                        gen_edge = float(sobel(gen_01.to(device))[:, 2].mean().item())
                    sharp_ratio = gen_edge / max(real_edge_energy, 1e-6)
                    val_metrics["sharpness_ratio"] = sharp_ratio
                    val_metrics["color_mean_l1"] = c_stats["color_mean_l1"]
                    val_metrics["color_std_l1"] = c_stats["color_std_l1"]

                    _save_real_vs_gen_panel(
                        real_01=real_panel_01,
                        gen_01=gen_01,
                        loop_prog_01=prog_01,
                        output_path=run_paths.samples / f"epoch_{epoch:03d}.jpg",
                        title=(
                            f"Latent {arch} (SD-VAE 128px, T={model.default_num_loops}, CFG={cfg_scale}) — "
                            f"Epoch {epoch} | Val={val_loss:.4f} | Sharp={sharp_ratio:.2f}"
                        ),
                        dpi=int(log_cfg.get("plot_dpi", 150)),
                    )

                logger.log_metrics(step=global_step, epoch=epoch, split="val", metrics=val_metrics)
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                ckpt = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                    "val_loss": val_loss,
                    "config": config,
                }
                torch.save(ckpt, run_paths.checkpoints / "last.pt")
                if is_best:
                    torch.save(ckpt, run_paths.checkpoints / "best.pt")

        # Final N=128 true semantic DINOv2-FID evaluation on EMA best checkpoint!
        best_ckpt = torch.load(run_paths.checkpoints / "best.pt", map_location=device, weights_only=False)
        ema_model.load_state_dict(best_ckpt["ema_state_dict"])
        ema_model.eval()
        n_fid = min(128, z_val.shape[0])
        fid_labels = torch.arange(n_fid, device=device) % model.num_classes
        fid_noise = torch.randn(
            (n_fid, model.in_channels, model.image_size, model.image_size),
            generator=torch.Generator(device="cpu").manual_seed(2026),
        ).to(device)
        z_gen_chunks: list[torch.Tensor] = []
        for i in range(0, n_fid, 32):
            with amp_autocast(device, precision):
                zg = ema_model.sample(
                    fid_labels[i : i + 32],
                    num_steps=num_inf_steps,
                    cfg_scale=cfg_scale,
                    sampler=sampler,
                    noise=fid_noise[i : i + 32],
                )
            z_gen_chunks.append(zg.float().cpu())
        gen_fid_01 = _decode_latents(vae, torch.cat(z_gen_chunks, dim=0), scaling_factor, device, batch_size=32)
        teacher = FrozenDINOv2Teacher(img_size=224).to(device)
        dinov2_fid = compute_dinov2_fid(
            teacher,
            real_ref_01[:n_fid] * 2.0 - 1.0,
            gen_fid_01 * 2.0 - 1.0,
            batch_size=32,
        )
        with torch.no_grad():
            gen_edge = float(sobel(gen_fid_01.to(device))[:, 2].mean().item())
        final_sharp = gen_edge / max(real_edge_energy, 1e-6)
        flops_results: list[dict[str, Any]] = []
        if bool(config.get("evaluation", {}).get("benchmark_flops", False)):
            import json

            # Match total core passes S * T = 32 across loop depths (1, 2, 4)
            schedule = [(32, 1), (16, 2), (8, 4)]
            logger.info("Running Latent SxT Matched-FLOPs DINOv2-FID Benchmark (S*T=32) ...")
            for s_steps, t_loops in schedule:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0_b = time.perf_counter()
                chunks_b: list[torch.Tensor] = []
                for i in range(0, n_fid, 32):
                    with amp_autocast(device, precision):
                        zb = ema_model.sample(
                            fid_labels[i : i + 32],
                            num_steps=s_steps,
                            num_loops=t_loops,
                            cfg_scale=cfg_scale,
                            sampler=sampler,
                            noise=fid_noise[i : i + 32],
                        )
                    chunks_b.append(zb.float().cpu())
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_ms = (time.perf_counter() - t0_b) * 1000.0
                imgs_b = _decode_latents(vae, torch.cat(chunks_b, dim=0), scaling_factor, device, batch_size=32)
                fid_b = compute_dinov2_fid(
                    teacher,
                    real_ref_01[:n_fid] * 2.0 - 1.0,
                    imgs_b * 2.0 - 1.0,
                    batch_size=32,
                )
                with torch.no_grad():
                    edge_b = float(sobel(imgs_b.to(device))[:, 2].mean().item())
                row_b = {
                    "steps": s_steps,
                    "loops": t_loops,
                    "dinov2_fid": fid_b,
                    "sharpness_ratio": edge_b / max(real_edge_energy, 1e-6),
                    "latency_ms": lat_ms,
                }
                flops_results.append(row_b)
                logger.info(
                    f"  [S={s_steps:2d}, T={t_loops}] DINOv2-FID={fid_b:.4f} | "
                    f"Sharp={row_b['sharpness_ratio']:.4f} | latency={lat_ms:.1f} ms"
                )
            (run_paths.root / "flops_dinov2_fid.json").write_text(
                json.dumps(flops_results, indent=2), encoding="utf-8"
            )

        plotter.plot_all(logger.records)
        logger.info(
            f"Finished Latent {arch} | best_val_loss={best_val_loss:.4f} | "
            f"DINOv2-FID(N={n_fid})={dinov2_fid:.4f} | SharpRatio={final_sharp:.4f} | "
            f"peak_vram_mb={get_peak_vram_mb(device):.1f}"
        )
    return {
        "run_dir": str(run_paths.root),
        "best_val_loss": best_val_loss,
        "dinov2_fid": dinov2_fid,
        "sharpness_ratio": final_sharp,
        "flops_results": flops_results,
        "num_params": num_params,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Latent-Space AetherLoop (IterativeUNet-FM or Looped-DiT).")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase3f_latent_flowers128.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cfg-scale", type=float, default=None)
    parser.add_argument("--benchmark-flops", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.cfg_scale is not None:
        cfg["training"]["cfg_scale"] = float(args.cfg_scale)
    if args.benchmark_flops:
        cfg.setdefault("evaluation", {})["benchmark_flops"] = True
    train_latent_fm(cfg, resume_path=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
