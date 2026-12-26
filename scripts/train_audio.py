"""Phase 4 Audio Generation CLI: AudioLoop-DiT Training & Matched-FLOPs Benchmark.

Usage examples:
    python scripts/train_audio.py --config configs/phase4_audio_loop.yaml
    python scripts/train_audio.py --config configs/phase4_audio_loop.yaml --benchmark-flops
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import DeepSupervisionLoss  # noqa: E402
from src.data import (  # noqa: E402
    SYNTHETIC_AUDIO_CLASSES,
    ESC50SpectrogramDataset,
    SyntheticAudioSpectrogramDataset,
    compute_feature_frechet_distance,
)
from src.models import AudioLoopDiT, compute_flow_matching_targets  # noqa: E402
from src.priors import compute_log_mel_l1, compute_spectral_convergence  # noqa: E402
from src.utils import (  # noqa: E402
    ExperimentLogger,
    MetricsPlotter,
    NonFiniteGuard,
    amp_autocast,
    create_run_dir,
    get_peak_vram_mb,
    load_config,
    mel_m11_to_waveform,
    resolve_device,
    save_flops_matched_benchmark_plot,
    save_spectrogram_generation_panel,
    save_waveform_wav,
    set_global_seed,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _extract_spec_features(mels: torch.Tensor) -> torch.Tensor:
    """Pool ``[B, 1, F, T]`` spectrograms to ``[B, 64]`` features for proxy FAD."""
    pooled = F.adaptive_avg_pool2d(mels.detach().float(), output_size=(8, 8))
    return pooled.flatten(1)


@torch.no_grad()
def benchmark_audio_matched_flops(
    model: AudioLoopDiT,
    real_mels: torch.Tensor,
    device: torch.device,
    precision: str,
    cfg_scale: float = 2.0,
    configs: Sequence[tuple[int, int]] = ((40, 1), (20, 2), (10, 4)),
    num_eval_samples: int = 64,
    batch_size: int = 32,
) -> dict[str, dict[str, float]]:
    """Benchmark ``(num_steps S, num_loops T)`` at matched inference FLOPs ``S * T``."""
    model.eval()
    real_feats = _extract_spec_features(real_mels.to(device))
    real_mean = real_mels.to(device).float().mean()
    real_std = real_mels.to(device).float().std(unbiased=False)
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
            rng = torch.Generator(device="cpu").manual_seed(54321 + offset)
            init_noise = torch.randn(
                (bs, 1, model.mel_bins, model.time_frames), generator=rng
            ).to(device)

            _sync_cuda(device)
            t0 = time.perf_counter()
            with amp_autocast(device, precision):
                gen = model.sample(
                    y,
                    num_steps=num_steps,
                    num_loops=num_loops,
                    cfg_scale=cfg_scale,
                    noise=init_noise,
                )
            _sync_cuda(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            gen_batches.append(gen.float())
            remaining -= bs
            offset += bs

        all_gen = torch.cat(gen_batches, dim=0)
        proxy_fad = compute_feature_frechet_distance(real_feats, _extract_spec_features(all_gen))
        results[label] = {
            "proxy_fid": proxy_fad,  # Reuses matched-FLOPs plot schema (Proxy FAD)
            "color_mean_l1": float((all_gen.mean() - real_mean).abs().item()),
            "color_std_l1": float((all_gen.std(unbiased=False) - real_std).abs().item()),
            "latency_ms": float(sum(latencies_ms) / max(len(latencies_ms), 1)),
        }

    return results


def train_audio_loop_dit(
    config: dict[str, Any],
    *,
    run_flops_benchmark: bool = False,
) -> dict[str, Any]:
    """Train and evaluate Phase 4 ``AudioLoopDiT`` with Flow-Matching Deep Supervision."""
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
    a_cfg = config["audio"]
    source = str(ds_cfg.get("source", "synthetic")).strip().lower()
    if source == "esc50":
        data_root = Path(str(config.get("data", {}).get("root", "data")))
        train_ds: Any = ESC50SpectrogramDataset(
            data_root=data_root,
            split="train",
            n_fft=int(a_cfg["n_fft"]),
            hop_length=int(a_cfg["hop_length"]),
            n_mels=int(a_cfg["n_mels"]),
            n_frames=int(a_cfg["n_frames"]),
            sample_rate=int(a_cfg["sample_rate"]),
        )
        val_ds: Any = ESC50SpectrogramDataset(
            data_root=data_root,
            split="val",
            n_fft=int(a_cfg["n_fft"]),
            hop_length=int(a_cfg["hop_length"]),
            n_mels=int(a_cfg["n_mels"]),
            n_frames=int(a_cfg["n_frames"]),
            sample_rate=int(a_cfg["sample_rate"]),
        )
        class_names = None
    else:
        train_ds = SyntheticAudioSpectrogramDataset.from_config(config, split="train")
        val_ds = SyntheticAudioSpectrogramDataset.from_config(config, split="val")
        class_names = SYNTHETIC_AUDIO_CLASSES

    batch_size = int(ds_cfg["batch_size"])
    num_workers = int(ds_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"

    train_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    model = AudioLoopDiT.from_config(config).to(device)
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
    save_samples_every = max(1, int(tr_cfg.get("save_samples_every_n_epochs", 5)))
    num_vis = int(tr_cfg.get("num_visual_samples", 8))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=float(tr_cfg.get("min_lr", 1e-5))
    )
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
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 20)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 100)))

    vis_labels = torch.arange(num_vis, device=device) % model.num_classes
    vis_noise = torch.randn(
        (num_vis, 1, model.mel_bins, model.time_frames),
        generator=torch.Generator(device="cpu").manual_seed(int(rep_cfg["seed"]) + 13),
    ).to(device)

    real_val_chunks: list[torch.Tensor] = []
    for batch in val_loader:
        real_val_chunks.append(batch["mel"])
        if sum(c.shape[0] for c in real_val_chunks) >= 128:
            break
    real_val_mels = torch.cat(real_val_chunks, dim=0)[:128]

    best_val_loss = float("inf")
    global_step = 0
    start_time = time.perf_counter()
    flops_summary: dict[str, dict[str, float]] = {}

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting Phase 4 AudioLoopDiT | T={model.default_num_loops} | "
            f"params={num_params:,} | hpss={model.use_hpss_anchor} | "
            f"device={device} | precision={precision} | run_dir={run_paths.root}"
        )

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                global_step += 1
                step_t0 = time.perf_counter()

                mel_clean = batch["mel"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                mel_t, t, v_target = compute_flow_matching_targets(mel_clean)

                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, precision):
                    out = model(mel_t, t, labels, return_all_outputs=True)
                    ds_res = criterion(out.loop_velocities, v_target)
                    loss = ds_res.total_loss

                if not guard.check_loss(loss, context=f"step_{global_step}_audio_loss"):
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
                        "samples_per_sec": float(mel_clean.shape[0]) / step_dt,
                    }
                    metrics.update(ds_res.per_loop_losses)
                    logger.log_metrics(
                        step=global_step, epoch=epoch, split="train", metrics=metrics, eta_seconds=eta
                    )

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            # Validation
            ema_model.eval()
            val_loss_accum = 0.0
            val_sc_accum = 0.0
            val_l1_accum = 0.0
            val_loop_accum: dict[str, float] = {}
            num_val_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    mel_clean = batch["mel"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    mel_t, t, v_target = compute_flow_matching_targets(mel_clean)
                    with amp_autocast(device, precision):
                        out = ema_model(mel_t, t, labels, return_all_outputs=True)
                        ds_res = criterion(out.loop_velocities, v_target)
                    t_view = t.view(-1, 1, 1, 1)
                    pred_clean = (mel_t + (1.0 - t_view) * out.final_velocity.float()).clamp(-1.0, 1.0)
                    val_loss_accum += float(ds_res.total_loss.item())
                    val_sc_accum += float(
                        compute_spectral_convergence(pred_clean + 1.0, mel_clean.float() + 1.0).item()
                    )
                    val_l1_accum += float(compute_log_mel_l1(pred_clean, mel_clean).item())
                    for k, v in ds_res.per_loop_losses.items():
                        val_loop_accum[k] = val_loop_accum.get(k, 0.0) + v
                    num_val_batches += 1

            denom = max(num_val_batches, 1)
            val_loss = val_loss_accum / denom
            val_metrics: dict[str, Any] = {
                "loss": val_loss,
                "spectral_convergence": val_sc_accum / denom,
                "mel_l1": val_l1_accum / denom,
                "vram_mb": get_peak_vram_mb(device),
            }
            for k, v in val_loop_accum.items():
                val_metrics[k] = v / denom

            if epoch % save_samples_every == 0 or epoch == epochs or epoch == 1:
                with amp_autocast(device, precision):
                    gen_mels, loop_prog = ema_model.sample_with_loop_progression(
                        vis_labels,
                        num_steps=num_inf_steps,
                        cfg_scale=cfg_scale,
                        noise=vis_noise,
                    )
                proxy_fad = compute_feature_frechet_distance(
                    _extract_spec_features(real_val_mels),
                    _extract_spec_features(gen_mels.cpu()),
                )
                val_metrics["proxy_fad"] = proxy_fad

                save_spectrogram_generation_panel(
                    sample_mels=gen_mels.cpu(),
                    loop_progression=loop_prog,
                    output_path=run_paths.samples / f"epoch_{epoch:03d}.jpg",
                    labels=vis_labels.cpu().tolist(),
                    class_names=class_names,
                    dpi=int(log_cfg.get("plot_dpi", 150)),
                    title=(
                        f"Phase 4 AudioLoop-DiT (T={model.default_num_loops}) — "
                        f"Epoch {epoch} | Val Loss={val_loss:.4f} | Proxy FAD={proxy_fad:.2f}"
                    ),
                )
                if bool(tr_cfg.get("export_wav", False)):
                    wav_dir = run_paths.root / "audio_samples" / f"epoch_{epoch:03d}"
                    for w_idx in range(min(4, gen_mels.shape[0])):
                        wav = mel_m11_to_waveform(
                            gen_mels[w_idx],
                            sample_rate=int(a_cfg["sample_rate"]),
                            n_fft=int(a_cfg["n_fft"]),
                            hop_length=int(a_cfg["hop_length"]),
                            n_mels=int(a_cfg["n_mels"]),
                        )
                        save_waveform_wav(
                            wav,
                            wav_dir / f"sample_{w_idx}_cls_{int(vis_labels[w_idx].item())}.wav",
                            sample_rate=int(a_cfg["sample_rate"]),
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
            logger.info("Running Milestone 4.4 matched-FLOPs audio benchmark (S*T = 40)...")
            flops_summary = benchmark_audio_matched_flops(
                model=ema_model,
                real_mels=real_val_mels,
                device=device,
                precision=precision,
                cfg_scale=cfg_scale,
                configs=((40, 1), (20, 2), (10, 4)),
                num_eval_samples=min(64, real_val_mels.shape[0]),
                batch_size=min(32, batch_size),
            )
            save_flops_matched_benchmark_plot(
                flops_summary,
                output_path=run_paths.plots / "flops_matched_benchmark.jpg",
                dpi=int(log_cfg.get("plot_dpi", 150)),
            )
            for lbl, stats in flops_summary.items():
                logger.info(
                    f"[Audio FLOPs=40] {lbl:<12} | proxy_fad={stats['proxy_fid']:.2f} | "
                    f"mean_l1={stats['color_mean_l1']:.4f} | latency={stats['latency_ms']:.1f} ms/batch"
                )

        peak_vram = get_peak_vram_mb(device)
        logger.info(
            f"Finished AudioLoopDiT | best_val_loss={best_val_loss:.4f} | peak_vram_mb={peak_vram:.1f}"
        )

    return {
        "run_dir": str(run_paths.root),
        "num_params": num_params,
        "best_val_loss": best_val_loss,
        "peak_vram_mb": peak_vram,
        "flops_summary": flops_summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train & benchmark Phase 4 AudioLoop-DiT.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase4_audio_loop.yaml",
        help="Path to Phase 4 YAML config.",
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
        help="Run Milestone 4.4 matched-FLOPs (S steps x T loops) benchmark after training.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config, overrides=args.override)
    train_audio_loop_dit(cfg, run_flops_benchmark=args.benchmark_flops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
