"""Phase 4B: 1D Latent Audio Flow-Matching Trainer (EnCodec 24 kHz + LoopedConvNeXt1DFM).

Trains ``LoopedConvNeXt1DFM`` on cached continuous ``facebook/encodec_24khz`` latents
from real ESC-50 audio, decoding periodic samples into crisp 24 kHz ``.wav`` files and
visual log-Mel spectrograms, plus an ``S * T = 32`` matched-FLOPs benchmark.

Usage:
    python scripts/cache_audio_latents.py
    python scripts/train_audio_latent_fm.py --config configs/phase4b_encodec_convnext_esc50.yaml --benchmark-flops
"""

from __future__ import annotations

import argparse
import copy
import json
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
import torch.nn.functional as F  # noqa: E402
import torchaudio.transforms as T  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import DeepSupervisionLoss  # noqa: E402
from src.data import compute_feature_frechet_distance  # noqa: E402
from src.data.audio_dataset import normalize_log_mel  # noqa: E402
from src.models import LoopedConvNeXt1DFM  # noqa: E402
from src.priors import compute_log_mel_l1, compute_spectral_convergence  # noqa: E402
from src.utils import (  # noqa: E402
    EnCodecLatentCodec,
    ExperimentLogger,
    MetricsPlotter,
    NonFiniteGuard,
    amp_autocast,
    create_run_dir,
    get_peak_vram_mb,
    load_config,
    resolve_device,
    save_waveform_wav,
    set_global_seed,
)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _compute_1d_fm_targets(
    z_clean: torch.Tensor,
    use_logit_normal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = z_clean.shape[0]
    x_0 = torch.randn_like(z_clean)
    if use_logit_normal:
        t = torch.sigmoid(torch.randn(b, device=z_clean.device, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
    else:
        t = torch.rand(b, device=z_clean.device, dtype=torch.float32)
    t_view = t.to(dtype=z_clean.dtype).view(b, 1, 1)
    z_t = (1.0 - t_view) * x_0 + t_view * z_clean
    return z_t, t, z_clean - x_0


def _wavs_to_mels(wavs_24k: torch.Tensor, sr: int = 24000) -> torch.Tensor:
    mel_tf = T.MelSpectrogram(sample_rate=sr, n_fft=1024, hop_length=256, n_mels=64)
    specs = mel_tf(wavs_24k.float().cpu())  # [B, 64, T]
    return normalize_log_mel(torch.log(specs.clamp(min=1e-5)))


def _save_audio_panel(
    real_mels: torch.Tensor,
    gen_mels: torch.Tensor,
    class_names: Sequence[str],
    class_ids: Sequence[int],
    output_path: Path,
    title: str,
    dpi: int = 150,
) -> Path:
    n = min(4, real_mels.shape[0], gen_mels.shape[0])
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 5.2))
    fig.patch.set_facecolor("white")
    for j in range(n):
        c_name = class_names[class_ids[j] % len(class_names)]
        axes[0, j].imshow(real_mels[j].numpy(), cmap="magma", origin="lower", aspect="auto")
        axes[0, j].set_title(f"Real: {c_name}", fontsize=9, fontweight="bold")
        axes[0, j].axis("off")

        axes[1, j].imshow(gen_mels[j].numpy(), cmap="magma", origin="lower", aspect="auto")
        axes[1, j].set_title(f"Gen: {c_name}", fontsize=9, fontweight="bold")
        axes[1, j].axis("off")
    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _pool_latent_feats(z: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool1d(z.detach().float(), output_size=8).flatten(1)


def augment_audio_latents(
    z: torch.Tensor,
    *,
    time_shift_max: int = 0,
    frame_mask_prob: float = 0.0,
) -> torch.Tensor:
    """Apply light train-time augmentations (circular time-shift & frame dropout) to ``[B, C, L]``."""
    out = z
    if time_shift_max > 0:
        b = out.shape[0]
        shifts = torch.randint(-int(time_shift_max), int(time_shift_max) + 1, (b,)).tolist()
        out = torch.stack([torch.roll(out[i], shifts=int(shifts[i]), dims=-1) for i in range(b)], dim=0)
    if frame_mask_prob > 0.0:
        mask = (torch.rand((out.shape[0], 1, out.shape[2]), device=out.device) >= float(frame_mask_prob)).to(out.dtype)
        out = out * mask
    return out


def train_audio_latent_fm(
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
    device = resolve_device(str(config["compute"].get("device", "auto")))
    precision = str(config["compute"].get("precision", "float16"))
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
            f"Audio latent cache not found at {cache_path}. Run: python scripts/cache_audio_latents.py"
        )
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    z_train = cache["train_latents"].float()
    y_train = cache["train_labels"].long()
    z_val = cache["val_latents"].float()
    y_val = cache["val_labels"].long()
    lat_mean = float(cache["latent_mean"])
    lat_std = float(cache["latent_std"])
    sample_rate = int(cache["sample_rate"])
    codec_model_id = str(cache["codec_model"])
    class_names = list(cache["class_names"])

    batch_size = int(ds_cfg["batch_size"])
    train_loader = DataLoader(TensorDataset(z_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(z_val, y_val), batch_size=batch_size, shuffle=False)

    codec = EnCodecLatentCodec(model_name=codec_model_id).to(device)
    model = LoopedConvNeXt1DFM.from_config(config).to(device)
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
    ema_decay = float(tr_cfg.get("ema_decay", 0.996))
    num_inf_steps = int(tr_cfg.get("num_inference_steps", 24))
    cfg_scale = float(tr_cfg.get("cfg_scale", 2.5))
    sampler = str(tr_cfg.get("sampler", "heun"))
    use_logit_normal = bool(tr_cfg.get("use_logit_normal_t", True))
    warmup_steps = int(tr_cfg.get("warmup_steps", 100))
    save_every = max(1, int(tr_cfg.get("save_samples_every_n_epochs", 10)))
    base_lr = float(tr_cfg["lr"])
    min_lr = float(tr_cfg.get("min_lr", 1e-5))

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=float(tr_cfg["weight_decay"]))
    total_steps = max(1, epochs * len(train_loader))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        min_ratio = min_lr / max(base_lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cos

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    guard = NonFiniteGuard(max_consecutive_bad_steps=int(num_cfg.get("max_consecutive_non_finite_steps", 5)))
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler("cuda") if device.type == "cuda" and precision == "float16" else None
    )
    max_grad_norm = float(num_cfg.get("max_grad_norm", 1.0))
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 100)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 500)))

    # Pick 4 distinct real validation clips for side-by-side Mel visual panels
    vis_ids = [0, 10, 20, 30]
    vis_labels = y_val[vis_ids].to(device)
    vis_real_z = z_val[vis_ids]
    vis_real_wav = codec.decode_continuous(vis_real_z * lat_std + lat_mean).squeeze(1).cpu()
    vis_real_mel = _wavs_to_mels(vis_real_wav, sr=sample_rate)
    vis_noise = torch.randn(
        (len(vis_ids), model.in_channels, model.seq_len),
        generator=torch.Generator(device="cpu").manual_seed(2026),
    ).to(device)

    best_val_loss = float("inf")
    global_step = 0
    start_epoch = 1
    time_shift_max = int(ds_cfg.get("time_shift_max", 0))
    frame_mask_prob = float(ds_cfg.get("frame_mask_prob", 0.0))
    t_start = time.perf_counter()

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
            f"Starting Phase 4B EnCodec LoopedConvNeXt1DFM | cache={cache_path.name} "
            f"({z_train.shape[0]} train) | latent={model.in_channels}x{model.seq_len} | "
            f"T={model.default_num_loops} | bptt={model.loop_engine.bptt_steps} | "
            f"shift={time_shift_max} mask={frame_mask_prob} | "
            f"params={num_params:,} | epochs={start_epoch}..{epochs} ({total_steps:,} steps) | device={device}"
        )

        for epoch in range(start_epoch, epochs + 1):
            model.train()
            for z_clean, labels in train_loader:
                global_step += 1
                step_t0 = time.perf_counter()
                z_clean = z_clean.to(device, non_blocking=True)
                if time_shift_max > 0 or frame_mask_prob > 0.0:
                    z_clean = augment_audio_latents(
                        z_clean, time_shift_max=time_shift_max, frame_mask_prob=frame_mask_prob
                    )
                labels = labels.to(device, non_blocking=True)
                z_t, t, v_tgt = _compute_1d_fm_targets(z_clean, use_logit_normal=use_logit_normal)

                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, precision):
                    out = model(z_t, t, labels, return_all_outputs=True)
                    ds_res = criterion(out.loop_velocities, v_tgt)
                    loss = ds_res.total_loss

                if not guard.check_loss(loss, context=f"step_{global_step}_audio_latent_loss"):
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

                _update_ema(ema_model, model, ema_decay)
                scheduler.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_dt = max(time.perf_counter() - step_t0, 1e-6)

                if global_step == 1 or global_step % log_every == 0 or global_step == total_steps:
                    elapsed = time.perf_counter() - t_start
                    eta = (elapsed / global_step) * max(total_steps - global_step, 0)
                    metrics: dict[str, Any] = {
                        "loss": float(loss.detach().item()),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": float(gh.total_norm),
                        "core_grad_norm": float(gh.core_norm or 0.0),
                        "vram_mb": get_peak_vram_mb(device),
                        "samples_per_sec": float(z_clean.shape[0]) / step_dt,
                    }
                    metrics.update(ds_res.per_loop_losses)
                    logger.log_metrics(step=global_step, epoch=epoch, split="train", metrics=metrics, eta_seconds=eta)

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                ema_model.eval()
                val_loss_acc = 0.0
                val_loops: dict[str, float] = {}
                n_val = 0
                with torch.no_grad():
                    for z_clean, labels in val_loader:
                        z_clean = z_clean.to(device)
                        labels = labels.to(device)
                        z_t, t, v_tgt = _compute_1d_fm_targets(z_clean, use_logit_normal=False)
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
                        gen_z = ema_model.sample(
                            vis_labels, num_steps=num_inf_steps, cfg_scale=cfg_scale, sampler=sampler, noise=vis_noise
                        )
                    gen_wav = codec.decode_continuous(gen_z.float() * lat_std + lat_mean).squeeze(1).cpu()
                    gen_mel = _wavs_to_mels(gen_wav, sr=sample_rate)
                    sc = float(compute_spectral_convergence(gen_mel + 1.0, vis_real_mel + 1.0).item())
                    l1 = float(compute_log_mel_l1(gen_mel, vis_real_mel).item())
                    val_metrics["spectral_convergence"] = sc
                    val_metrics["mel_l1"] = l1

                    _save_audio_panel(
                        vis_real_mel,
                        gen_mel,
                        class_names,
                        [int(c.item()) for c in vis_labels.cpu()],
                        run_paths.samples / f"epoch_{epoch:03d}.jpg",
                        title=f"Phase 4B EnCodec 24kHz LoopedConvNeXt1D — Ep {epoch} | Val={val_loss:.4f} | SC={sc:.3f}",
                        dpi=int(log_cfg.get("plot_dpi", 150)),
                    )
                    if epoch == epochs:
                        wav_dir = run_paths.root / "wav_samples"
                        for j in range(gen_wav.shape[0]):
                            c_name = class_names[int(vis_labels[j].item()) % len(class_names)]
                            save_waveform_wav(gen_wav[j], wav_dir / f"gen_{j}_{c_name}_24k.wav", sample_rate=sample_rate)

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

        # S*T=32 Matched-FLOPs benchmark on EnCodec latent FAD
        best_ckpt = torch.load(run_paths.checkpoints / "best.pt", map_location=device, weights_only=False)
        ema_model.load_state_dict(best_ckpt["ema_state_dict"])
        ema_model.eval()
        flops_results: list[dict[str, Any]] = []
        if bool(config.get("evaluation", {}).get("benchmark_flops", False)):
            n_eval = min(64, z_val.shape[0])
            eval_labels = y_val[:n_eval].to(device)
            real_feats = _pool_latent_feats(z_val[:n_eval].to(device))
            eval_noise = torch.randn(
                (n_eval, model.in_channels, model.seq_len),
                generator=torch.Generator(device="cpu").manual_seed(999),
            ).to(device)
            logger.info("Running Phase 4B EnCodec SxT Matched-FLOPs Benchmark (S*T=32) ...")
            for s_steps, t_loops in ((32, 1), (16, 2), (8, 4)):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0_b = time.perf_counter()
                with amp_autocast(device, precision):
                    zb = ema_model.sample(
                        eval_labels,
                        num_steps=s_steps,
                        num_loops=t_loops,
                        cfg_scale=cfg_scale,
                        sampler=sampler,
                        noise=eval_noise,
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_ms = (time.perf_counter() - t0_b) * 1000.0
                fad_b = compute_feature_frechet_distance(real_feats, _pool_latent_feats(zb))
                row = {
                    "steps": s_steps,
                    "loops": t_loops,
                    "latent_fad": float(fad_b),
                    "latency_ms": float(lat_ms),
                }
                flops_results.append(row)
                logger.info(f"  [S={s_steps:2d}, T={t_loops}] LatentFAD={fad_b:.4f} | latency={lat_ms:.1f} ms")
            (run_paths.root / "flops_encodec_fad.json").write_text(
                json.dumps(flops_results, indent=2), encoding="utf-8"
            )

        plotter.plot_all(logger.records)
        logger.info(
            f"Finished Phase 4B EnCodec LoopedConvNeXt1DFM | best_val_loss={best_val_loss:.4f} | "
            f"peak_vram_mb={get_peak_vram_mb(device):.1f}"
        )
    return {
        "run_dir": str(run_paths.root),
        "best_val_loss": best_val_loss,
        "num_params": num_params,
        "flops_results": flops_results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Phase 4B EnCodec 24 kHz LoopedConvNeXt1DFM.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase4b_encodec_convnext_esc50.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--benchmark-flops", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.benchmark_flops:
        cfg.setdefault("evaluation", {})["benchmark_flops"] = True
    train_audio_latent_fm(cfg, resume_path=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
