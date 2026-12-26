"""Phase 6: Single Unified Multi-Modal AetherLoop Training & Generation CLI.

Jointly trains **one single weight-tied ``UnifiedAetherLoop`` core** across four tasks:
  1. ``image_cls`` — Image Classification (real CIFAR-10)
  2. ``image_gen`` — Color RGB Generation via Flow-Matching (real CIFAR-10)
  3. ``audio_gen`` — Mel-Spectrogram Generation via Flow-Matching + HPSS
  4. ``text_gen``  — Causal Character-Level Text Generation (TinyShakespeare or fallback)

Usage:
    python scripts/train_unified.py --config configs/phase6_unified_aetherloop.yaml
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import textwrap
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
    CharTextDataset,
    ESC50SpectrogramDataset,
    RGBImageGenDataset,
    SYNTHETIC_AUDIO_CLASSES,
    SyntheticAudioSpectrogramDataset,
    compute_color_channel_stats,
    denormalize_rgb,
)
from src.models import UnifiedAetherLoop, compute_flow_matching_targets  # noqa: E402
from src.priors import compute_log_mel_l1, compute_spectral_convergence  # noqa: E402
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
TASK_ORDER: tuple[str, ...] = ("image_cls", "image_gen", "audio_gen", "text_gen")


def _cycle(loader: DataLoader[Any]):
    while True:
        for batch in loader:
            yield batch


def compute_patch_seam_ratio(x: torch.Tensor, patch_size: int) -> float:
    """Measure patch-boundary choppiness: ratio of gradient energy ON vs. INSIDE patch borders.

    Values near ``1.0`` indicate smooth continuous images/spectrograms; values ``> 1.25``
    indicate visible checkerboard / patch-seam artifacts.
    """
    if patch_size <= 1 or x.shape[-1] <= patch_size or x.shape[-2] <= patch_size:
        return 1.0
    xf = x.detach().float()
    dx = (xf[:, :, :, 1:] - xf[:, :, :, :-1]).abs()  # [B, C, H, W-1]
    dy = (xf[:, :, 1:, :] - xf[:, :, :-1, :]).abs()  # [B, C, H-1, W]

    bx_mask = torch.zeros(dx.shape[-1], dtype=torch.bool, device=xf.device)
    bx_mask[patch_size - 1 :: patch_size] = True
    by_mask = torch.zeros(dy.shape[-2], dtype=torch.bool, device=xf.device)
    by_mask[patch_size - 1 :: patch_size] = True

    border_energy = 0.5 * (dx[:, :, :, bx_mask].mean() + dy[:, :, by_mask, :].mean())
    inner_energy = 0.5 * (dx[:, :, :, ~bx_mask].mean() + dy[:, :, ~by_mask, :].mean())
    return float((border_energy / inner_energy.clamp(min=1e-6)).item())


def _sample_fm_targets(
    x_clean: torch.Tensor,
    use_logit_normal_t: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct flow-matching targets with optional logit-normal timestep emphasis."""
    if not use_logit_normal_t:
        return compute_flow_matching_targets(x_clean)
    b = x_clean.shape[0]
    t = torch.sigmoid(torch.randn(b, device=x_clean.device, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
    return compute_flow_matching_targets(x_clean, t=t)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _save_unified_sample_panel(
    images_01: torch.Tensor,
    mels: torch.Tensor,
    generated_text: str,
    cls_acc: float,
    epoch: int,
    output_path: Path,
    dpi: int = 150,
    image_labels: Sequence[int] | None = None,
    image_class_names: Sequence[str] | None = None,
    audio_labels: Sequence[int] | None = None,
    audio_class_names: Sequence[str] | None = None,
    cls_dataset_label: str = "CIFAR-10",
) -> Path:
    """Export a unified multi-modal JPG panel: Images + Spectrograms + Text + Cls Acc."""
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.25)

    # Top row: 4 generated RGB images
    n_img = min(4, images_01.shape[0])
    img_names = image_class_names if image_class_names is not None else CIFAR10_CLASS_NAMES
    for i in range(n_img):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(images_01[i].permute(1, 2, 0).clamp(0.0, 1.0).numpy())
        lbl_str = ""
        if image_labels is not None:
            lbl_str = img_names[image_labels[i] % len(img_names)]
        ax.set_title(f"Gen Image: {lbl_str}", fontsize=9, fontweight="bold")
        ax.axis("off")

    # Bottom-left (cols 0-1): 2 generated Mel spectrograms
    n_aud = min(2, mels.shape[0])
    for i in range(n_aud):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(mels[i, 0].numpy(), cmap="magma", origin="lower", aspect="auto")
        a_lbl = ""
        if audio_labels is not None:
            if audio_class_names is not None:
                a_lbl = audio_class_names[audio_labels[i] % len(audio_class_names)]
            else:
                a_lbl = f"cls_{audio_labels[i]}"
        ax.set_title(f"Gen Audio Mel: {a_lbl}", fontsize=9, fontweight="bold")
        ax.axis("off")

    # Bottom-right (cols 2-3): generated text + classification accuracy card
    ax_txt = fig.add_subplot(gs[1, 2:])
    ax_txt.axis("off")
    wrapped = "\n".join(textwrap.wrap(generated_text.replace("\n", " / "), width=54)[:10])
    card = (
        f"Image Classification ({cls_dataset_label} Val Acc): {cls_acc * 100.0:.2f}%\n"
        f"--------------------------------------------------\n"
        f"Generated Text Sample:\n{wrapped}"
    )
    ax_txt.text(
        0.02,
        0.92,
        card,
        va="top",
        ha="left",
        family="monospace",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f5f5f5", "edgecolor": "#bbbbbb"},
    )
    ax_txt.set_title("Text Generation & Image Classification", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        f"Phase 6 Unified AetherLoop (Single Shared Core) — Epoch {epoch}",
        fontsize=12.5,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _text_ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
    )


def train_unified_aetherloop(
    config: dict[str, Any],
    *,
    allow_text_fallback: bool = True,
) -> dict[str, Any]:
    """Train and evaluate the single unified multi-modal AetherLoop model."""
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
    m_cfg = config["model"]
    data_root = Path(str(config.get("data", {}).get("root", "data")))
    batch_size = int(ds_cfg["batch_size"])
    num_workers = int(ds_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"

    # 1. Image dataset (real CIFAR-10, Flowers-102 RGB, or cached SD-VAE latent Flowers-102)
    img_source = str(ds_cfg.get("image_source", "cifar10"))
    raw_img_tr = ds_cfg.get("image_train_samples", 4096)
    raw_img_va = ds_cfg.get("image_val_samples", 512)
    is_latent_img = img_source == "flowers102_latent"
    latent_vae: nn.Module | None = None
    latent_scaling = 0.18215
    image_class_names: Sequence[str] = CIFAR10_CLASS_NAMES
    cls_dataset_label = "CIFAR-10"
    real_rgb_ref: torch.Tensor | None = None

    if is_latent_img:
        from diffusers import AutoencoderKL

        cache_path = REPO_ROOT / str(ds_cfg.get("image_cache_path", "data/latents/flowers102_128_sdvae.pt"))
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        latent_scaling = float(cache["scaling_factor"])
        z_tr = cache["train_latents"].float()
        y_tr = cache["train_labels"].long()
        z_va = cache["val_latents"].float()
        y_va = cache["val_labels"].long()
        if raw_img_va is not None:
            z_va = z_va[: int(raw_img_va)]
            y_va = y_va[: int(raw_img_va)]
        real_rgb_ref = cache["real_panel_01"].float()

        class _LatentDictDS(torch.utils.data.Dataset[dict[str, torch.Tensor]]):
            def __init__(self, z: torch.Tensor, y: torch.Tensor) -> None:
                self.z = z
                self.y = y

            def __len__(self) -> int:
                return int(self.z.shape[0])

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                return {"image": self.z[idx], "label": self.y[idx]}

        img_train_ds: Any = _LatentDictDS(z_tr, y_tr)
        img_val_ds: Any = _LatentDictDS(z_va, y_va)
        image_class_names = tuple(f"cls_{i}" for i in range(int(cache["num_classes"])))
        cls_dataset_label = "Flowers-102 (SD-VAE)"
        latent_vae = (
            AutoencoderKL.from_pretrained(str(cache["vae_model"]), torch_dtype=torch.float16)
            .to(device)
            .eval()
        )
        for p in latent_vae.parameters():
            p.requires_grad = False
    else:
        img_train_ds = RGBImageGenDataset(
            source=img_source,  # type: ignore[arg-type]
            data_root=data_root,
            split="train",
            image_size=int(m_cfg.get("image_size", 32)),
            max_samples=int(raw_img_tr) if raw_img_tr is not None else None,
            horizontal_flip=bool(ds_cfg.get("horizontal_flip", True)),
        )
        img_val_ds = RGBImageGenDataset(
            source=img_source,  # type: ignore[arg-type]
            data_root=data_root,
            split="val",
            image_size=int(m_cfg.get("image_size", 32)),
            max_samples=int(raw_img_va) if raw_img_va is not None else None,
            horizontal_flip=False,
        )

    # 2. Audio dataset (real ESC-50 when present, or synthetic fallback)
    audio_source = str(ds_cfg.get("audio_source", "synthetic")).strip().lower()
    audio_class_names: Sequence[str] | None = SYNTHETIC_AUDIO_CLASSES
    if audio_source == "esc50":
        aud_train_ds: Any = ESC50SpectrogramDataset(
            data_root=data_root,
            split="train",
            n_fft=int(a_cfg["n_fft"]),
            hop_length=int(a_cfg["hop_length"]),
            n_mels=int(a_cfg["n_mels"]),
            n_frames=int(a_cfg["n_frames"]),
            sample_rate=int(a_cfg["sample_rate"]),
        )
        aud_val_ds: Any = ESC50SpectrogramDataset(
            data_root=data_root,
            split="val",
            n_fft=int(a_cfg["n_fft"]),
            hop_length=int(a_cfg["hop_length"]),
            n_mels=int(a_cfg["n_mels"]),
            n_frames=int(a_cfg["n_frames"]),
            sample_rate=int(a_cfg["sample_rate"]),
        )
        audio_class_names = None
    else:
        aud_train_ds = SyntheticAudioSpectrogramDataset(
            num_samples=int(ds_cfg.get("audio_train_samples", 512)),
            sample_rate=int(a_cfg["sample_rate"]),
            duration_seconds=float(a_cfg["duration_seconds"]),
            n_fft=int(a_cfg["n_fft"]),
            hop_length=int(a_cfg["hop_length"]),
            n_mels=int(a_cfg["n_mels"]),
            n_frames=int(a_cfg["n_frames"]),
            seed=int(rep_cfg["seed"]),
            cache_in_memory=True,
        )
        aud_val_ds = SyntheticAudioSpectrogramDataset(
            num_samples=int(ds_cfg.get("audio_val_samples", 128)),
            sample_rate=int(a_cfg["sample_rate"]),
            duration_seconds=float(a_cfg["duration_seconds"]),
            n_fft=int(a_cfg["n_fft"]),
            hop_length=int(a_cfg["hop_length"]),
            n_mels=int(a_cfg["n_mels"]),
            n_frames=int(a_cfg["n_frames"]),
            seed=int(rep_cfg["seed"]) + 100_000,
            cache_in_memory=True,
        )

    # 3. Text dataset (real TinyShakespeare if downloaded, else built-in excerpt)
    seq_len = int(ds_cfg.get("text_seq_len", m_cfg.get("max_text_len", 64)))
    raw_txt_tr = ds_cfg.get("text_train_samples", 1024)
    raw_txt_va = ds_cfg.get("text_val_samples", 128)
    txt_train_ds, txt_source = CharTextDataset.from_data_root(
        data_root=data_root,
        seq_len=seq_len,
        split="train",
        max_samples=int(raw_txt_tr) if raw_txt_tr is not None else None,
        allow_fallback=allow_text_fallback,
    )
    txt_val_ds, _ = CharTextDataset.from_data_root(
        data_root=data_root,
        seq_len=seq_len,
        split="val",
        tokenizer=txt_train_ds.tokenizer,
        max_samples=int(raw_txt_va) if raw_txt_va is not None else None,
        allow_fallback=allow_text_fallback,
    )
    tokenizer = txt_train_ds.tokenizer

    img_train_loader = DataLoader(img_train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    img_val_loader = DataLoader(img_val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    aud_train_loader = DataLoader(aud_train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    aud_val_loader = DataLoader(aud_val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    txt_train_loader = DataLoader(txt_train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    txt_val_loader = DataLoader(txt_val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    img_iter = _cycle(img_train_loader)
    aud_iter = _cycle(aud_train_loader)
    txt_iter = _cycle(txt_train_loader)

    model = UnifiedAetherLoop.from_config(
        config,
        vocab_size=tokenizer.vocab_size,
        audio_num_classes=aud_train_ds.num_classes,
    ).to(device)
    p_stats = model.parameter_breakdown()

    tr_cfg = config["training"]
    ema_decay = float(tr_cfg.get("ema_decay", 0.0))
    use_ema = ema_decay > 0.0
    ema_model: UnifiedAetherLoop | None = (
        copy.deepcopy(model).eval() if use_ema else None
    )
    use_logit_normal_t = bool(tr_cfg.get("use_logit_normal_t", False))
    sampler = str(tr_cfg.get("sampler", "euler"))
    warmup_steps = int(tr_cfg.get("warmup_steps", 0))

    ds_cfg_loss = config["deep_supervision"]
    num_cfg = config["numerics"]
    cls_criterion = DeepSupervisionLoss(
        loss_fn=nn.CrossEntropyLoss(),
        schedule=ds_cfg_loss["schedule"],
        decay=float(ds_cfg_loss["decay"]),
        normalize=bool(ds_cfg_loss["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )
    flow_criterion = DeepSupervisionLoss(
        loss_fn=nn.MSELoss(),
        schedule=ds_cfg_loss["schedule"],
        decay=float(ds_cfg_loss["decay"]),
        normalize=bool(ds_cfg_loss["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )
    text_criterion = DeepSupervisionLoss(
        loss_fn=_text_ce_loss,
        schedule=ds_cfg_loss["schedule"],
        decay=float(ds_cfg_loss["decay"]),
        normalize=bool(ds_cfg_loss["normalize"]),
        check_finite=bool(num_cfg.get("check_finite_loss", True)),
    )

    epochs = int(tr_cfg["epochs"])
    steps_per_epoch = int(tr_cfg.get("steps_per_epoch", 64))
    num_inf_steps = int(tr_cfg.get("num_inference_steps", 15))
    cfg_scale = float(tr_cfg.get("cfg_scale", 2.0))
    prompt_str = str(tr_cfg.get("text_prompt", "First Citizen:\n"))
    max_new_tokens = int(tr_cfg.get("text_max_new_tokens", 96))

    base_lr = float(tr_cfg["lr"])
    min_lr = float(tr_cfg.get("min_lr", 1e-5))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    total_steps = max(1, epochs * steps_per_epoch)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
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
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 25)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 100)))

    best_score = float("inf")
    global_step = 0
    start_time = time.perf_counter()
    final_metrics: dict[str, Any] = {}
    generated_text = ""

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting Phase 6 UnifiedAetherLoop | T={model.default_num_loops} | "
            f"shared_core={p_stats['shared_loop_engine_params']:,} | "
            f"adapters={p_stats['adapter_params']:,} | total={p_stats['total_params']:,} | "
            f"data=({img_source}, {audio_source}, {txt_source}) | device={device}"
        )

        for epoch in range(1, epochs + 1):
            model.train()
            for step_in_epoch in range(1, steps_per_epoch + 1):
                task = TASK_ORDER[(global_step) % len(TASK_ORDER)]
                t_step0 = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)

                if task == "image_cls":
                    batch = next(img_iter)
                    imgs = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    bs = imgs.shape[0]
                    with amp_autocast(device, precision):
                        out = model.forward_image_cls(imgs, return_all_outputs=True)
                        ds_res = cls_criterion(out.loop_outputs, labels)
                elif task == "image_gen":
                    batch = next(img_iter)
                    imgs = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    bs = imgs.shape[0]
                    x_t, t, v_tgt = _sample_fm_targets(imgs, use_logit_normal_t=use_logit_normal_t)
                    with amp_autocast(device, precision):
                        out = model.forward_image_gen(x_t, t, labels, return_all_outputs=True)
                        ds_res = flow_criterion(out.loop_outputs, v_tgt)
                elif task == "audio_gen":
                    batch = next(aud_iter)
                    mels = batch["mel"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    bs = mels.shape[0]
                    mel_t, t, v_tgt = _sample_fm_targets(mels, use_logit_normal_t=use_logit_normal_t)
                    with amp_autocast(device, precision):
                        out = model.forward_audio_gen(mel_t, t, labels, return_all_outputs=True)
                        ds_res = flow_criterion(out.loop_outputs, v_tgt)
                else:  # text_gen
                    batch = next(txt_iter)
                    inp = batch["input_ids"].to(device, non_blocking=True)
                    tgt = batch["target_ids"].to(device, non_blocking=True)
                    bs = inp.shape[0]
                    with amp_autocast(device, precision):
                        out = model.forward_text_gen(inp, return_all_outputs=True)
                        ds_res = text_criterion(out.loop_outputs, tgt)

                if not guard.check_loss(ds_res.total_loss, context=task):
                    continue

                loss_val = float(ds_res.total_loss.detach().item())
                if scaler is not None:
                    scaler.scale(ds_res.total_loss).backward()
                else:
                    ds_res.total_loss.backward()
                stepped, grad_health = guard.step_or_skip(
                    optimizer=optimizer,
                    model=model,
                    max_grad_norm=max_grad_norm,
                    core_module=model.core,
                    scaler=scaler,
                )
                if not stepped:
                    continue

                core_gn = float(grad_health.core_norm or 0.0)
                if ema_model is not None:
                    _update_ema(ema_model, model, ema_decay)
                scheduler.step()
                global_step += 1

                if global_step == 1 or global_step % log_every == 0 or step_in_epoch == steps_per_epoch:
                    dt = max(time.perf_counter() - t_step0, 1e-6)
                    elapsed = time.perf_counter() - start_time
                    eta = (elapsed / max(global_step, 1)) * max(total_steps - global_step, 0)
                    metrics: dict[str, Any] = {
                        "loss": loss_val,
                        "task": task,
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": float(grad_health.total_norm),
                        "core_grad_norm": core_gn,
                        "vram_mb": get_peak_vram_mb(device),
                        "samples_per_sec": bs / dt,
                    }
                    metrics.update(ds_res.per_loop_losses)
                    logger.log_metrics(
                        step=global_step,
                        epoch=epoch,
                        split="train",
                        metrics=metrics,
                        eta_seconds=eta,
                    )

                if global_step % plot_every == 0:
                    plotter.plot_from_jsonl(run_paths.metrics_jsonl)

            # --- Multi-modal validation across all 4 tasks ---
            eval_model = ema_model if ema_model is not None else model
            eval_model.eval()
            cls_correct = 0
            cls_total = 0
            cls_loss_acc = 0.0
            imggen_loss_acc = 0.0
            audgen_loss_acc = 0.0
            aud_sc_acc = 0.0
            aud_l1_acc = 0.0
            txt_loss_acc = 0.0
            n_img_val = 0
            n_aud_val = 0
            n_txt_val = 0
            real_img_sample: torch.Tensor | None = None

            with torch.no_grad():
                for batch in img_val_loader:
                    imgs = batch["image"].to(device)
                    labels = batch["label"].to(device)
                    if real_img_sample is None:
                        real_img_sample = denormalize_rgb(imgs[:32].float().cpu())
                    with amp_autocast(device, precision):
                        out_c = eval_model.forward_image_cls(imgs, return_all_outputs=True)
                        cls_loss_acc += float(cls_criterion(out_c.loop_outputs, labels).total_loss.item())
                        preds = out_c.final_output.argmax(dim=-1)
                        cls_correct += int((preds == labels).sum().item())
                        cls_total += int(labels.numel())

                        x_t, t, v_tgt = compute_flow_matching_targets(imgs)
                        out_g = eval_model.forward_image_gen(x_t, t, labels, return_all_outputs=True)
                        imggen_loss_acc += float(flow_criterion(out_g.loop_outputs, v_tgt).total_loss.item())
                    n_img_val += 1

                for batch in aud_val_loader:
                    mels = batch["mel"].to(device)
                    labels = batch["label"].to(device)
                    mel_t, t, v_tgt = compute_flow_matching_targets(mels)
                    with amp_autocast(device, precision):
                        out_a = eval_model.forward_audio_gen(mel_t, t, labels, return_all_outputs=True)
                        audgen_loss_acc += float(flow_criterion(out_a.loop_outputs, v_tgt).total_loss.item())
                    t_v = t.view(-1, 1, 1, 1)
                    pred_mel = (mel_t + (1.0 - t_v) * out_a.final_output.float()).clamp(-1.0, 1.0)
                    aud_sc_acc += float(compute_spectral_convergence(pred_mel + 1.0, mels.float() + 1.0).item())
                    aud_l1_acc += float(compute_log_mel_l1(pred_mel, mels).item())
                    n_aud_val += 1

                for batch in txt_val_loader:
                    inp = batch["input_ids"].to(device)
                    tgt = batch["target_ids"].to(device)
                    with amp_autocast(device, precision):
                        out_t = eval_model.forward_text_gen(inp, return_all_outputs=True)
                        txt_loss_acc += float(text_criterion(out_t.loop_outputs, tgt).total_loss.item())
                    n_txt_val += 1

            cls_val_acc = cls_correct / max(cls_total, 1)
            cls_val_loss = cls_loss_acc / max(n_img_val, 1)
            imggen_val_loss = imggen_loss_acc / max(n_img_val, 1)
            audgen_val_loss = audgen_loss_acc / max(n_aud_val, 1)
            txt_val_loss = txt_loss_acc / max(n_txt_val, 1)
            mean_val_loss = 0.25 * (cls_val_loss + imggen_val_loss + audgen_val_loss + txt_val_loss)

            # Generate all 3 generative modalities (use EMA model when active)
            vis_img_ids = [0, 4, 6, 8] if is_latent_img else [0, 1, 2, 7]
            img_vis_labels = torch.tensor(vis_img_ids, dtype=torch.long, device=device) % model.image_num_classes
            aud_vis_labels = torch.tensor([0, 3], dtype=torch.long, device=device) % model.audio_num_classes
            prompt_ids = tokenizer.encode(prompt_str).unsqueeze(0).to(device)

            with amp_autocast(device, precision):
                gen_imgs_raw = eval_model.sample_images(
                    img_vis_labels, num_steps=num_inf_steps, cfg_scale=cfg_scale, sampler=sampler  # type: ignore[arg-type]
                )
                gen_mels = eval_model.sample_audio(
                    aud_vis_labels, num_steps=num_inf_steps, cfg_scale=cfg_scale, sampler=sampler  # type: ignore[arg-type]
                )
                gen_ids = eval_model.generate_text(
                    prompt_ids, max_new_tokens=max_new_tokens, temperature=0.75, top_k=12
                )

            if is_latent_img and latent_vae is not None:
                with torch.no_grad():
                    z_dec = (gen_imgs_raw.to(device=device, dtype=torch.float16) / latent_scaling)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                        dec_m11 = latent_vae.decode(z_dec).sample  # type: ignore[operator]
                gen_imgs_01 = denormalize_rgb(dec_m11.float().cpu())
                img_seam = 1.0
                real_ref_cmp = real_rgb_ref
            else:
                gen_imgs_01 = denormalize_rgb(gen_imgs_raw.float().cpu())
                img_seam = compute_patch_seam_ratio(gen_imgs_01, model.image_patch_size)
                real_ref_cmp = real_img_sample
            gen_mels_cpu = gen_mels.float().cpu()
            aud_seam = compute_patch_seam_ratio(gen_mels_cpu, model.audio_patch_size)
            generated_text = tokenizer.decode(gen_ids[0].cpu())
            color_stats = (
                compute_color_channel_stats(gen_imgs_01, real_ref_cmp)
                if real_ref_cmp is not None
                else {"color_mean_l1": 0.0, "color_std_l1": 0.0}
            )

            # Optional Phase 7 Griffin-Lim & Neural HiFi-GAN .wav export
            if bool(tr_cfg.get("export_wav", False)) and (epoch == epochs or epoch == 1):
                from src.utils.vocoder import HiFiGANVocoder, mel_m11_to_waveform, save_waveform_wav

                voc_mode = str(tr_cfg.get("vocoder", "griffin_lim")).strip().lower()
                wav_dir = run_paths.root / "audio_samples" / f"epoch_{epoch:03d}"
                wav_dir.mkdir(parents=True, exist_ok=True)
                sr_out = int(a_cfg["sample_rate"])
                if voc_mode in ("griffin_lim", "both"):
                    for wi in range(gen_mels_cpu.shape[0]):
                        wav = mel_m11_to_waveform(
                            gen_mels_cpu[wi],
                            sample_rate=sr_out,
                            n_fft=int(a_cfg["n_fft"]),
                            hop_length=int(a_cfg["hop_length"]),
                            n_mels=int(a_cfg["n_mels"]),
                        )
                        save_waveform_wav(wav, wav_dir / f"unified_audio_{wi}_gl.wav", sample_rate=sr_out)
                if voc_mode in ("hifigan", "both"):
                    hifi = HiFiGANVocoder().to(device)
                    for wi in range(gen_mels_cpu.shape[0]):
                        wav_h = hifi.mel_m11_to_waveform(gen_mels_cpu[wi])
                        save_waveform_wav(wav_h, wav_dir / f"unified_audio_{wi}_hifigan.wav", sample_rate=sr_out)
                    del hifi

            sample_jpg = _save_unified_sample_panel(
                images_01=gen_imgs_01,
                mels=gen_mels_cpu,
                generated_text=generated_text,
                cls_acc=cls_val_acc,
                epoch=epoch,
                output_path=run_paths.samples / f"epoch_{epoch:03d}.jpg",
                dpi=int(log_cfg.get("plot_dpi", 150)),
                image_labels=img_vis_labels.cpu().tolist(),
                image_class_names=image_class_names,
                audio_labels=aud_vis_labels.cpu().tolist(),
                audio_class_names=audio_class_names,
                cls_dataset_label=cls_dataset_label,
            )

            final_metrics = {
                "loss": mean_val_loss,
                "cls_val_acc": cls_val_acc,
                "cls_val_loss": cls_val_loss,
                "imggen_val_loss": imggen_val_loss,
                "color_mean_l1": color_stats["color_mean_l1"],
                "img_seam_ratio": img_seam,
                "audgen_val_loss": audgen_val_loss,
                "aud_seam_ratio": aud_seam,
                "spectral_convergence": aud_sc_acc / max(n_aud_val, 1),
                "mel_l1": aud_l1_acc / max(n_aud_val, 1),
                "text_val_loss": txt_val_loss,
                "text_val_bpc": txt_val_loss / math.log(2.0),
                "vram_mb": get_peak_vram_mb(device),
            }
            logger.log_metrics(step=global_step, epoch=epoch, split="val", metrics=final_metrics)

            (run_paths.root / "generated_text.txt").write_text(generated_text, encoding="utf-8")

            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict() if ema_model is not None else None,
                "val_loss": mean_val_loss,
                "metrics": final_metrics,
                "vocab": tokenizer.itos,
                "config": config,
            }
            torch.save(ckpt, run_paths.checkpoints / "last.pt")
            if mean_val_loss < best_score:
                best_score = mean_val_loss
                torch.save(ckpt, run_paths.checkpoints / "best.pt")

        plotter.plot_from_jsonl(run_paths.metrics_jsonl)
        logger.info(
            f"Finished Phase 6 UnifiedAetherLoop | best_mean_val_loss={best_score:.4f} | "
            f"cls_acc={final_metrics['cls_val_acc']*100:.2f}% | "
            f"peak_vram_mb={get_peak_vram_mb(device):.1f} | sample={sample_jpg}"
        )

    return {
        "run_dir": str(run_paths.root),
        "metrics": final_metrics,
        "parameter_breakdown": p_stats,
        "data_sources": {
            "image": img_source,
            "audio": audio_source,
            "text": txt_source,
        },
        "generated_text": generated_text,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6 Unified Multi-Modal AetherLoop trainer.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase6_unified_aetherloop.yaml",
        help="Path to Phase 6 YAML config.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--audio-source", type=str, default=None, choices=("synthetic", "esc50"))
    args = parser.parse_args(argv)

    base_cfg = REPO_ROOT / "configs" / "base.yaml"
    cfg = load_config(args.config, base_config_path=base_cfg if base_cfg.is_file() else None)
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.steps_per_epoch is not None:
        cfg["training"]["steps_per_epoch"] = int(args.steps_per_epoch)
    if args.audio_source is not None:
        cfg["dataset"]["audio_source"] = args.audio_source

    train_unified_aetherloop(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
