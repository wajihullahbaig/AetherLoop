"""Phase 2 OCR Training & Benchmarking CLI (Dual-Space Looped OCR vs. Autoregressive Baseline).

Usage examples:
    python scripts/train_ocr.py --config configs/phase2_ocr_dual.yaml
    python scripts/train_ocr.py --config configs/phase2_ocr_dual.yaml --benchmark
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
    EMNISTWordDataset,
    OCRTokenizer,
    SyntheticOCRDataset,
    compute_cer,
    compute_warp_epe,
    compute_wer,
)
from src.models import (  # noqa: E402
    AutoregressiveOCRBaseline,
    DualSpaceLoopedOCR,
    apply_random_token_mask,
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
    save_ocr_benchmark_comparison_plot,
    save_ocr_unmasking_strip,
    set_global_seed,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _build_ocr_datasets(
    config: dict[str, Any],
    tokenizer: OCRTokenizer,
) -> tuple[Any, Any]:
    ds_cfg = config["dataset"]
    source = str(ds_cfg.get("source", "synthetic")).strip().lower()
    if source == "emnist":
        data_root = Path(str(config.get("data", {}).get("root", "data")))
        base_seed = int(config.get("reproducibility", {}).get("seed", 42))
        train_ds: Any = EMNISTWordDataset(
            data_root=data_root,
            split="train",
            num_samples=int(ds_cfg.get("train_samples", 2000)),
            image_height=int(ds_cfg.get("image_height", 32)),
            image_width=int(ds_cfg.get("image_width", 128)),
            in_channels=int(config["model"].get("in_channels", 3)),
            max_text_len=int(ds_cfg.get("max_text_len", 16)),
            warp_type=ds_cfg.get("warp_type", "both"),
            max_displacement=float(ds_cfg.get("max_displacement", 0.16)),
            noise_std=float(ds_cfg.get("noise_std", 0.02)),
            seed=base_seed,
            tokenizer=tokenizer,
        )
        val_ds: Any = EMNISTWordDataset(
            data_root=data_root,
            split="val",
            num_samples=int(ds_cfg.get("val_samples", 400)),
            image_height=int(ds_cfg.get("image_height", 32)),
            image_width=int(ds_cfg.get("image_width", 128)),
            in_channels=int(config["model"].get("in_channels", 3)),
            max_text_len=int(ds_cfg.get("max_text_len", 16)),
            warp_type=ds_cfg.get("warp_type", "both"),
            max_displacement=float(ds_cfg.get("max_displacement", 0.16)),
            noise_std=float(ds_cfg.get("noise_std", 0.02)),
            seed=base_seed + 100_000,
            tokenizer=tokenizer,
        )
        return train_ds, val_ds

    return (
        SyntheticOCRDataset.from_config(config, split="train", tokenizer=tokenizer),
        SyntheticOCRDataset.from_config(config, split="val", tokenizer=tokenizer),
    )


def _masked_token_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask_bool: torch.Tensor,
) -> torch.Tensor:
    """Weighted cross-entropy combining masked-position focus (0.8) and full-sequence anchor (0.2)."""
    vocab = logits.shape[-1]
    all_ce = F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1))
    masked_logits = logits[mask_bool]
    masked_targets = targets[mask_bool]
    masked_ce = F.cross_entropy(masked_logits, masked_targets)
    return 0.8 * masked_ce + 0.2 * all_ce


def train_dual_ocr(config: dict[str, Any]) -> dict[str, Any]:
    """Train and evaluate ``DualSpaceLoopedOCR`` with dual-space Deep Supervision."""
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

    tokenizer = OCRTokenizer()
    train_ds, val_ds = _build_ocr_datasets(config, tokenizer)
    ds_cfg = config["dataset"]
    batch_size = int(ds_cfg["batch_size"])
    num_workers = int(ds_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"

    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    model = DualSpaceLoopedOCR.from_config(config, vocab_size=tokenizer.vocab_size).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    ds_loss_cfg = config["deep_supervision"]
    num_cfg = config["numerics"]
    flow_criterion = DeepSupervisionLoss(
        loss_fn=compute_warp_epe,
        schedule=ds_loss_cfg["schedule"],
        decay=float(ds_loss_cfg["decay"]),
        normalize=bool(ds_loss_cfg["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )
    img_criterion = DeepSupervisionLoss(
        loss_fn=nn.L1Loss(),
        schedule=ds_loss_cfg["schedule"],
        decay=float(ds_loss_cfg["decay"]),
        normalize=bool(ds_loss_cfg["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )
    text_criterion = DeepSupervisionLoss(
        loss_fn=_masked_token_ce_loss,
        schedule=ds_loss_cfg["schedule"],
        decay=float(ds_loss_cfg["decay"]),
        normalize=bool(ds_loss_cfg["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )

    tr_cfg = config["training"]
    epochs = int(tr_cfg["epochs"])
    flow_w = float(tr_cfg["flow_loss_weight"])
    img_w = float(tr_cfg["image_loss_weight"])
    text_w = float(tr_cfg["text_loss_weight"])
    min_mask = float(tr_cfg.get("min_mask_ratio", 0.15))
    max_mask = float(tr_cfg.get("max_mask_ratio", 1.0))
    unmask_steps = int(tr_cfg.get("unmask_steps", 4))
    save_samples_every = max(1, int(tr_cfg.get("save_samples_every_n_epochs", 3)))
    num_visual_samples = int(tr_cfg.get("num_visual_samples", 4))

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
    max_grad_norm = float(num_cfg.get("max_grad_norm", 1.0))
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 20)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 100)))

    best_val_cer = float("inf")
    best_val_wer = float("inf")
    last_val_latency_ms = 0.0
    global_step = 0
    start_time = time.perf_counter()

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting Phase 2 DualSpaceLoopedOCR | params={num_params:,} | "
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
                tokens = batch["tokens"].to(device, non_blocking=True)
                masked_tokens, mask_bool = apply_random_token_mask(
                    tokens,
                    mask_token_id=tokenizer.MASK_ID,
                    min_mask_ratio=min_mask,
                    max_mask_ratio=max_mask,
                )

                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, precision):
                    out = model(warped_img, masked_tokens, return_all_outputs=True)
                    flow_res = flow_criterion(out.vision_output.loop_flows, gt_flow)
                    img_res = img_criterion(out.vision_output.loop_warped, clean_img)
                    text_res = text_criterion(out.loop_logits, tokens, mask_bool=mask_bool)
                    loss = (
                        flow_w * flow_res.total_loss
                        + img_w * img_res.total_loss
                        + text_w * text_res.total_loss
                    )

                if not guard.check_loss(loss, context=f"step_{global_step}_loss"):
                    continue

                loss.backward()
                stepped, grad_health = guard.step_or_skip(
                    optimizer=optimizer,
                    model=model,
                    max_grad_norm=max_grad_norm,
                    core_module=model.core,
                )
                if not stepped:
                    continue

                scheduler.step()
                _sync_cuda(device)
                step_dt = max(time.perf_counter() - step_t0, 1e-6)

                if global_step % log_every == 0 or global_step == 1 or global_step == total_steps:
                    elapsed = time.perf_counter() - start_time
                    eta = (elapsed / global_step) * max(total_steps - global_step, 0)
                    metrics: dict[str, Any] = {
                        "loss": float(loss.detach().item()),
                        "flow_epe": float(
                            compute_warp_epe(
                                out.vision_output.final_flow.detach().float(), gt_flow.float()
                            ).item()
                        ),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": grad_health.total_norm,
                        "core_grad_norm": (
                            grad_health.core_norm if grad_health.core_norm is not None else 0.0
                        ),
                        "vram_mb": get_peak_vram_mb(device),
                        "samples_per_sec": float(warped_img.shape[0]) / step_dt,
                    }
                    metrics.update(text_res.per_loop_losses)
                    logger.log_metrics(
                        step=global_step, epoch=epoch, split="train", metrics=metrics, eta_seconds=eta
                    )

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            # Validation with iterative masked-diffusion decoding
            model.eval()
            all_preds: list[str] = []
            all_targets: list[str] = []
            val_loss_accum = 0.0
            val_epe_accum = 0.0
            val_latency_accum = 0.0
            num_val_batches = 0
            vis_bundle: dict[str, Any] = {}

            with torch.no_grad():
                for b_idx, batch in enumerate(val_loader):
                    warped_img = batch["warped_image"].to(device, non_blocking=True)
                    clean_img = batch["clean_image"].to(device, non_blocking=True)
                    gt_flow = batch["gt_flow"].to(device, non_blocking=True)
                    tokens = batch["tokens"].to(device, non_blocking=True)
                    gt_texts = list(batch["text"])

                    all_mask = torch.full_like(tokens, tokenizer.MASK_ID)
                    all_mask_bool = torch.ones_like(tokens, dtype=torch.bool)
                    with amp_autocast(device, precision):
                        val_out = model(warped_img, all_mask, return_all_outputs=True)
                        f_res = flow_criterion(val_out.vision_output.loop_flows, gt_flow)
                        t_res = text_criterion(val_out.loop_logits, tokens, mask_bool=all_mask_bool)
                        val_loss_accum += float(
                            (flow_w * f_res.total_loss + text_w * t_res.total_loss).item()
                        )
                        val_epe_accum += float(
                            compute_warp_epe(
                                val_out.vision_output.final_flow.float(), gt_flow.float()
                            ).item()
                        )

                    _sync_cuda(device)
                    t0 = time.perf_counter()
                    with amp_autocast(device, precision):
                        dec_res = model.decode_iterative(
                            warped_img, tokenizer, unmask_steps=unmask_steps
                        )
                    _sync_cuda(device)
                    val_latency_accum += (time.perf_counter() - t0) * 1000.0

                    all_preds.extend(dec_res.decoded_texts)
                    all_targets.extend(gt_texts)
                    num_val_batches += 1

                    if b_idx == 0:
                        vis_bundle = {
                            "warped_images": warped_img.detach().cpu(),
                            "straightened_images": dec_res.vision_output.final_warped.detach().cpu(),
                            "clean_images": clean_img.detach().cpu(),
                            "unmasking_history": dec_res.unmasking_history,
                            "gt_texts": gt_texts,
                        }

            denom = max(num_val_batches, 1)
            val_cer = compute_cer(all_preds, all_targets)
            val_wer = compute_wer(all_preds, all_targets)
            last_val_latency_ms = val_latency_accum / denom

            logger.log_metrics(
                step=global_step,
                epoch=epoch,
                split="val",
                metrics={
                    "loss": val_loss_accum / denom,
                    "val_cer": val_cer,
                    "val_wer": val_wer,
                    "val_epe": val_epe_accum / denom,
                    "vram_mb": get_peak_vram_mb(device),
                },
            )

            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_cer": val_cer,
                "val_wer": val_wer,
                "config": config,
            }
            torch.save(ckpt, run_paths.checkpoints / "last.pt")
            if val_cer < best_val_cer:
                best_val_cer = val_cer
                best_val_wer = val_wer
                torch.save(ckpt, run_paths.checkpoints / "best.pt")

            if vis_bundle and (epoch % save_samples_every == 0 or epoch == epochs or epoch == 1):
                save_ocr_unmasking_strip(
                    warped_images=vis_bundle["warped_images"],
                    straightened_images=vis_bundle["straightened_images"],
                    clean_images=vis_bundle["clean_images"],
                    unmasking_history=vis_bundle["unmasking_history"],
                    gt_texts=vis_bundle["gt_texts"],
                    tokenizer=tokenizer,
                    output_path=run_paths.samples / f"epoch_{epoch:03d}.jpg",
                    max_samples=num_visual_samples,
                    dpi=int(log_cfg.get("plot_dpi", 150)),
                    title=f"Phase 2 Dual-Space OCR — Epoch {epoch} (CER={val_cer:.3f}, WER={val_wer:.3f})",
                )

            plotter.plot_all(logger.records)

        peak_vram = get_peak_vram_mb(device)
        logger.info(
            f"Finished DualSpaceLoopedOCR | best_val_cer={best_val_cer:.4f} | "
            f"best_val_wer={best_val_wer:.4f} | peak_vram_mb={peak_vram:.1f} | "
            f"val_latency_ms={last_val_latency_ms:.2f}"
        )

    return {
        "run_dir": str(run_paths.root),
        "num_params": num_params,
        "val_cer": best_val_cer,
        "val_wer": best_val_wer,
        "peak_vram_mb": peak_vram,
        "latency_ms": last_val_latency_ms,
    }


def train_autoregressive_baseline(config: dict[str, Any]) -> dict[str, Any]:
    """Train and evaluate ``AutoregressiveOCRBaseline`` under matched settings for Milestone 2.3."""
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

    tokenizer = OCRTokenizer()
    train_ds, val_ds = _build_ocr_datasets(config, tokenizer)
    ds_cfg = config["dataset"]
    m_cfg = config["model"]
    batch_size = int(ds_cfg["batch_size"])
    num_workers = int(ds_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"

    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    model = AutoregressiveOCRBaseline(
        vocab_size=tokenizer.vocab_size,
        max_text_len=int(ds_cfg.get("max_text_len", 16)),
        in_channels=int(m_cfg.get("in_channels", 3)),
        d_model=int(m_cfg.get("d_model", 192)),
        n_heads=int(m_cfg.get("n_heads", 6)),
        ffn_mult=int(m_cfg.get("ffn_mult", 3)),
        num_layers=2,
        dropout=float(m_cfg.get("dropout", 0.1)),
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tr_cfg = config["training"]
    num_cfg = config["numerics"]
    epochs = int(tr_cfg["epochs"])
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
    max_grad_norm = float(num_cfg.get("max_grad_norm", 1.0))
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 20)))

    best_val_cer = float("inf")
    best_val_wer = float("inf")
    last_val_latency_ms = 0.0
    global_step = 0
    start_time = time.perf_counter()

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting Phase 2 AutoregressiveOCRBaseline | params={num_params:,} | "
            f"device={device} | precision={precision} | run_dir={run_paths.root}"
        )

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                global_step += 1
                step_t0 = time.perf_counter()

                warped_img = batch["warped_image"].to(device, non_blocking=True)
                tokens = batch["tokens"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, precision):
                    logits = model(warped_img, tokens)
                    loss = F.cross_entropy(
                        logits.reshape(-1, tokenizer.vocab_size), tokens.reshape(-1)
                    )

                if not guard.check_loss(loss, context=f"ar_step_{global_step}_loss"):
                    continue

                loss.backward()
                stepped, grad_health = guard.step_or_skip(
                    optimizer=optimizer, model=model, max_grad_norm=max_grad_norm
                )
                if not stepped:
                    continue

                scheduler.step()
                _sync_cuda(device)
                step_dt = max(time.perf_counter() - step_t0, 1e-6)

                if global_step % log_every == 0 or global_step == 1 or global_step == total_steps:
                    elapsed = time.perf_counter() - start_time
                    eta = (elapsed / global_step) * max(total_steps - global_step, 0)
                    logger.log_metrics(
                        step=global_step,
                        epoch=epoch,
                        split="train",
                        metrics={
                            "loss": float(loss.detach().item()),
                            "lr": float(scheduler.get_last_lr()[0]),
                            "grad_norm": grad_health.total_norm,
                            "vram_mb": get_peak_vram_mb(device),
                            "samples_per_sec": float(warped_img.shape[0]) / step_dt,
                        },
                        eta_seconds=eta,
                    )

            model.eval()
            all_preds: list[str] = []
            all_targets: list[str] = []
            val_loss_accum = 0.0
            val_latency_accum = 0.0
            num_val_batches = 0

            with torch.no_grad():
                for batch in val_loader:
                    warped_img = batch["warped_image"].to(device, non_blocking=True)
                    tokens = batch["tokens"].to(device, non_blocking=True)
                    gt_texts = list(batch["text"])

                    with amp_autocast(device, precision):
                        logits = model(warped_img, tokens)
                        val_loss_accum += float(
                            F.cross_entropy(
                                logits.reshape(-1, tokenizer.vocab_size), tokens.reshape(-1)
                            ).item()
                        )

                    _sync_cuda(device)
                    t0 = time.perf_counter()
                    with amp_autocast(device, precision):
                        _, pred_texts = model.decode_greedy(warped_img, tokenizer)
                    _sync_cuda(device)
                    val_latency_accum += (time.perf_counter() - t0) * 1000.0

                    all_preds.extend(pred_texts)
                    all_targets.extend(gt_texts)
                    num_val_batches += 1

            denom = max(num_val_batches, 1)
            val_cer = compute_cer(all_preds, all_targets)
            val_wer = compute_wer(all_preds, all_targets)
            last_val_latency_ms = val_latency_accum / denom

            logger.log_metrics(
                step=global_step,
                epoch=epoch,
                split="val",
                metrics={
                    "loss": val_loss_accum / denom,
                    "val_cer": val_cer,
                    "val_wer": val_wer,
                    "vram_mb": get_peak_vram_mb(device),
                },
            )

            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_cer": val_cer,
                "val_wer": val_wer,
                "config": config,
            }
            torch.save(ckpt, run_paths.checkpoints / "last.pt")
            if val_cer < best_val_cer:
                best_val_cer = val_cer
                best_val_wer = val_wer
                torch.save(ckpt, run_paths.checkpoints / "best.pt")

            plotter.plot_all(logger.records)

        peak_vram = get_peak_vram_mb(device)
        logger.info(
            f"Finished AutoregressiveOCRBaseline | best_val_cer={best_val_cer:.4f} | "
            f"best_val_wer={best_val_wer:.4f} | peak_vram_mb={peak_vram:.1f} | "
            f"val_latency_ms={last_val_latency_ms:.2f}"
        )

    return {
        "run_dir": str(run_paths.root),
        "num_params": num_params,
        "val_cer": best_val_cer,
        "val_wer": best_val_wer,
        "peak_vram_mb": peak_vram,
        "latency_ms": last_val_latency_ms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train & benchmark Phase 2 Dual-Space OCR.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase2_ocr_dual.yaml",
        help="Path to Phase 2 YAML config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dot-separated config override (repeatable).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark DualSpaceLoopedOCR vs. AutoregressiveOCRBaseline and export comparison JPG.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    base_cfg = load_config(args.config, overrides=args.override)

    if args.benchmark:
        dual_cfg = copy.deepcopy(base_cfg)
        dual_cfg["experiment"]["run_name"] = "dual_space_looped"
        ar_cfg = copy.deepcopy(base_cfg)
        ar_cfg["experiment"]["run_name"] = "autoregressive_baseline"

        summaries = {
            "Dual-Space Looped": train_dual_ocr(dual_cfg),
            "Autoregressive": train_autoregressive_baseline(ar_cfg),
        }

        out_root = Path(str(base_cfg["experiment"]["output_root"]))
        phase = str(base_cfg["experiment"]["phase"])
        comp_path = out_root / phase / "comparison_dual_vs_ar.jpg"
        save_ocr_benchmark_comparison_plot(
            summaries,
            output_path=comp_path,
            dpi=int(base_cfg["logging"].get("plot_dpi", 150)),
        )
        print("\n=== Phase 2 OCR Benchmark Summary ===")
        for label, s in summaries.items():
            print(
                f"{label:<20} | params={s['num_params']:,} | val_cer={s['val_cer']:.4f} | "
                f"val_wer={s['val_wer']:.4f} | peak_vram={s['peak_vram_mb']:.1f} MB | "
                f"latency={s['latency_ms']:.2f} ms/batch"
            )
        print(f"Saved comparison plot: {comp_path}")
        return 0

    train_dual_ocr(base_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
