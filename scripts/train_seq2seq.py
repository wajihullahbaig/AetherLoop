"""Milestone 3 (Phase 8): Train & evaluate multi-modal LoopedT5Seq2Seq.

Supports two built-in zero-download tasks on locally cached ``t5-small``:
  1. ``reasoning``      — Procedural multi-hop modular variable-chain tracking
                          (tests whether loop depth T aids iterative reasoning
                          and extrapolates to T=6, 8 at inference time).
  2. ``flowers102_v2t`` — Multi-modal Vision-to-Text: feeds cached 16x16x4
                          Flowers-102 SD-VAE latent tokens through
                          ``ModalityPrefixProjector`` into the looped T5 encoder
                          and decodes the class identifier ``"flower_042"``.

Usage:
    python scripts/train_seq2seq.py --config configs/phase8_looped_t5_seq2seq.yaml
    python scripts/train_seq2seq.py --config configs/phase8_looped_t5_seq2seq.yaml --task flowers102_v2t --epochs 5
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import LoopedT5Seq2Seq  # noqa: E402
from src.utils import (  # noqa: E402
    ExperimentLogger,
    MetricsPlotter,
    NonFiniteGuard,
    create_run_dir,
    get_peak_vram_mb,
    load_config,
    resolve_device,
    set_global_seed,
)


class MultiHopReasoningDataset(Dataset[tuple[str, str]]):
    """Procedural multi-hop variable-chain tracking dataset (mod-base arithmetic)."""

    def __init__(
        self,
        num_samples: int,
        min_hops: int = 3,
        max_hops: int = 6,
        mod_base: int = 10,
        seed: int = 42,
    ) -> None:
        super().__init__()
        rng = random.Random(seed)
        self.items: list[tuple[str, str]] = []
        for _ in range(int(num_samples)):
            hops = rng.randint(int(min_hops), int(max_hops))
            val = rng.randint(0, mod_base - 1)
            stmts = [f"v0={val}"]
            order = list(range(1, hops + 1))
            for idx in order:
                op = rng.choice(("+", "-"))
                delta = rng.randint(1, 5)
                stmts.append(f"v{idx}=v{idx - 1}{op}{delta}")
                if op == "+":
                    val = (val + delta) % mod_base
                else:
                    val = (val - delta) % mod_base
            # Shuffle intermediate assignments slightly on half the examples to demand lookup!
            if rng.random() < 0.5 and len(stmts) > 2:
                head = stmts[0]
                tail = stmts[1:]
                rng.shuffle(tail)
                stmts = [head] + tail
            prompt = f"track mod {mod_base}: " + "; ".join(stmts) + f"; find v{hops}"
            answer = str(val)
            self.items.append((prompt, answer))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.items[idx]


class FlowersV2TDataset(Dataset[tuple[torch.Tensor, str, str]]):
    """Multi-modal Vision-to-Text dataset backed by cached SD-VAE Flowers-102 latents."""

    def __init__(
        self,
        latents: torch.Tensor,
        labels: torch.Tensor,
        pool_kernel: int = 2,
    ) -> None:
        super().__init__()
        self.latents = latents.float()
        self.labels = labels.long()
        self.pool_kernel = int(pool_kernel)

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, str]:
        z = self.latents[idx]  # [4, 16, 16]
        if self.pool_kernel > 1:
            z = F.avg_pool2d(z.unsqueeze(0), kernel_size=self.pool_kernel).squeeze(0)
        tokens = z.flatten(1).transpose(0, 1).contiguous()  # [N, 4]
        cls_id = int(self.labels[idx].item())
        return tokens, "identify flower class:", f"flower_{cls_id:03d}"


class DINOv2V2TDataset(Dataset[tuple[torch.Tensor, str, str]]):
    """Multi-modal Vision-to-Text dataset backed by cached DINOv2-Small ``[N, D]`` tokens."""

    def __init__(self, tokens: torch.Tensor, labels: torch.Tensor) -> None:
        super().__init__()
        self.tokens = tokens.float()
        self.labels = labels.long()

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, str]:
        cls_id = int(self.labels[idx].item())
        return self.tokens[idx], "identify flower class:", f"flower_{cls_id:03d}"


class EnCodecA2TDataset(Dataset[tuple[torch.Tensor, str, str]]):
    """Multi-modal Audio-to-Text dataset backed by cached EnCodec 24 kHz ``[128, 128]`` latents."""

    def __init__(
        self,
        latents: torch.Tensor,
        labels: torch.Tensor,
        class_names: Sequence[str],
        pool_kernel: int = 4,
    ) -> None:
        super().__init__()
        self.latents = latents.float()
        self.labels = labels.long()
        self.class_names = [str(n).replace("_", " ") for n in class_names]
        self.pool_kernel = int(pool_kernel)

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, str]:
        z = self.latents[idx]  # [128, 128]
        if self.pool_kernel > 1:
            z = F.avg_pool1d(z.unsqueeze(0), kernel_size=self.pool_kernel).squeeze(0)
        tokens = z.transpose(0, 1).contiguous()  # [L', 128]
        cls_id = int(self.labels[idx].item())
        return tokens, "identify sound class:", self.class_names[cls_id % len(self.class_names)]


def _collate_a2t(batch: list[tuple[torch.Tensor, str, str]], tokenizer: Any) -> dict[str, Any]:
    aud = torch.stack([b[0] for b in batch], dim=0)
    prompts = [b[1] for b in batch]
    answers = [b[2] for b in batch]
    enc = tokenizer(prompts, padding=True, truncation=True, max_length=32, return_tensors="pt")
    tgt = tokenizer(answers, padding=True, truncation=True, max_length=16, return_tensors="pt")["input_ids"]
    labels = tgt.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
        "answers": answers,
        "vision_tokens": None,
        "audio_tokens": aud,
    }


def _cycle_loader(loader: DataLoader[Any]):
    while True:
        for batch in loader:
            yield batch


def _save_joint_depth_scaling_plot(
    results: list[dict[str, Any]],
    output_path: Path,
    title: str,
    dpi: int = 150,
) -> Path:
    loops = [int(r["num_loops"]) for r in results]
    vis_acc = [float(r["vision_exact_match"]) * 100.0 for r in results]
    aud_acc = [float(r["audio_exact_match"]) * 100.0 for r in results]
    vis_loss = [float(r["vision_val_loss"]) for r in results]
    aud_loss = [float(r["audio_val_loss"]) for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    fig.patch.set_facecolor("white")
    axes[0].plot(loops, vis_acc, marker="o", linewidth=2.2, color="#1d4ed8", label="Vision (Flowers-102, 102 cls)")
    axes[0].plot(loops, aud_acc, marker="s", linewidth=2.2, color="#059669", label="Audio (ESC-50, 50 cls)")
    for x, yv, ya in zip(loops, vis_acc, aud_acc):
        axes[0].annotate(f"{yv:.1f}%", (x, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color="#1d4ed8")
        axes[0].annotate(f"{ya:.1f}%", (x, ya), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.5, color="#059669")
    axes[0].set_title("Exact-Match Accuracy vs. Loop Depth T", fontweight="bold")
    axes[0].set_xlabel("Shared Encoder Loop Depth (T)")
    axes[0].set_ylabel("Exact Match (%)")
    axes[0].set_xticks(loops)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(loops, vis_loss, marker="o", linewidth=2.2, color="#1d4ed8", label="Vision CE Loss")
    axes[1].plot(loops, aud_loss, marker="s", linewidth=2.2, color="#059669", label="Audio CE Loss")
    axes[1].set_title("Validation CE Loss vs. Loop Depth T", fontweight="bold")
    axes[1].set_xlabel("Shared Encoder Loop Depth (T)")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].set_xticks(loops)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle(title, fontsize=11.8, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _save_depth_scaling_plot(
    results: list[dict[str, Any]],
    output_path: Path,
    title: str,
    dpi: int = 150,
) -> Path:
    loops = [int(r["num_loops"]) for r in results]
    accs = [float(r["exact_match"]) * 100.0 for r in results]
    losses = [float(r["val_loss"]) for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(loops, accs, marker="o", linewidth=2.2, color="#1d4ed8")
    for x, y in zip(loops, accs):
        axes[0].annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    axes[0].set_title("Exact-Match Accuracy vs. Loop Depth T", fontweight="bold")
    axes[0].set_xlabel("Encoder Loop Depth (T)")
    axes[0].set_ylabel("Exact Match (%)")
    axes[0].set_xticks(loops)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(loops, losses, marker="s", linewidth=2.2, color="#b45309")
    for x, y in zip(loops, losses):
        axes[1].annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    axes[1].set_title("Validation CE Loss vs. Loop Depth T", fontweight="bold")
    axes[1].set_xlabel("Encoder Loop Depth (T)")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].set_xticks(loops)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _collate_text(batch: list[tuple[str, str]], tokenizer: Any) -> dict[str, Any]:
    prompts = [b[0] for b in batch]
    answers = [b[1] for b in batch]
    enc = tokenizer(prompts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    tgt = tokenizer(answers, padding=True, truncation=True, max_length=16, return_tensors="pt")["input_ids"]
    labels = tgt.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
        "answers": answers,
        "vision_tokens": None,
    }


def _collate_v2t(batch: list[tuple[torch.Tensor, str, str]], tokenizer: Any) -> dict[str, Any]:
    vis = torch.stack([b[0] for b in batch], dim=0)
    prompts = [b[1] for b in batch]
    answers = [b[2] for b in batch]
    enc = tokenizer(prompts, padding=True, truncation=True, max_length=32, return_tensors="pt")
    tgt = tokenizer(answers, padding=True, truncation=True, max_length=16, return_tensors="pt")["input_ids"]
    labels = tgt.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
        "answers": answers,
        "vision_tokens": vis,
    }


@torch.no_grad()
def _evaluate_at_loop_depth(
    model: LoopedT5Seq2Seq,
    loader: DataLoader[Any],
    tokenizer: Any,
    device: torch.device,
    num_loops: int,
    max_new_tokens: int = 8,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    n_batches = 0
    t0 = time.perf_counter()

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        vis = batch["vision_tokens"].to(device) if batch.get("vision_tokens") is not None else None
        aud = batch["audio_tokens"].to(device) if batch.get("audio_tokens") is not None else None

        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            vision_tokens=vis,
            audio_tokens=aud,
            num_loops=num_loops,
            return_all_outputs=False,
        )
        assert out.loss is not None
        loss_sum += float(out.loss.item())

        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            vision_tokens=vis,
            audio_tokens=aud,
            num_loops=num_loops,
            max_new_tokens=max_new_tokens,
        )
        preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for p, tgt_str in zip(preds, batch["answers"]):
            if p.strip() == tgt_str.strip():
                correct += 1
            total += 1
        n_batches += 1

    dt = max(time.perf_counter() - t0, 1e-6)
    return {
        "num_loops": float(num_loops),
        "val_loss": loss_sum / max(n_batches, 1),
        "exact_match": float(correct) / max(total, 1),
        "latency_s": dt,
        "samples": float(total),
    }


def _train_joint_seq2seq(
    config: dict[str, Any],
    tokenizer: Any,
    run_paths: Any,
    plotter: MetricsPlotter,
    device: torch.device,
) -> dict[str, Any]:
    ds_cfg = config["dataset"]
    m_cfg = config["model"]
    tr_cfg = config["training"]
    log_cfg = config["logging"]
    model_name = str(m_cfg.get("model_name", "t5-small"))
    batch_size = int(ds_cfg.get("batch_size", 32))
    val_n = int(ds_cfg.get("val_samples", 400))

    v_cache = torch.load(REPO_ROOT / str(ds_cfg["vision_cache_path"]), map_location="cpu", weights_only=False)
    a_cache = torch.load(REPO_ROOT / str(ds_cfg["audio_cache_path"]), map_location="cpu", weights_only=False)
    vis_train = DINOv2V2TDataset(v_cache["train_tokens"], v_cache["train_labels"])
    vis_val = DINOv2V2TDataset(v_cache["val_tokens"][:val_n], v_cache["val_labels"][:val_n])
    aud_pool = int(ds_cfg.get("audio_pool", 4))
    aud_train = EnCodecA2TDataset(a_cache["train_latents"], a_cache["train_labels"], a_cache["class_names"], pool_kernel=aud_pool)
    aud_val = EnCodecA2TDataset(a_cache["val_latents"][:val_n], a_cache["val_labels"][:val_n], a_cache["class_names"], pool_kernel=aud_pool)

    vis_tr_loader = DataLoader(vis_train, batch_size=batch_size, shuffle=True, collate_fn=lambda b: _collate_v2t(b, tokenizer))
    vis_va_loader = DataLoader(vis_val, batch_size=batch_size, shuffle=False, collate_fn=lambda b: _collate_v2t(b, tokenizer))
    aud_tr_loader = DataLoader(aud_train, batch_size=batch_size, shuffle=True, collate_fn=lambda b: _collate_a2t(b, tokenizer))
    aud_va_loader = DataLoader(aud_val, batch_size=batch_size, shuffle=False, collate_fn=lambda b: _collate_a2t(b, tokenizer))
    vis_iter = _cycle_loader(vis_tr_loader)
    aud_iter = _cycle_loader(aud_tr_loader)

    model = LoopedT5Seq2Seq.from_config(config).to(device)
    p_stats = model.parameter_breakdown()
    epochs = int(tr_cfg.get("epochs", 8))
    steps_per_epoch = int(tr_cfg.get("steps_per_epoch", 250))
    total_steps = max(1, epochs * steps_per_epoch)
    base_lr = float(tr_cfg.get("lr", 5e-4))
    min_lr = float(tr_cfg.get("min_lr", 2e-5))
    warmup_steps = int(tr_cfg.get("warmup_steps", 120))
    eval_loops = [int(x) for x in tr_cfg.get("eval_loops", [1, 2, 4, 6, 8, 12])]

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        weight_decay=float(tr_cfg.get("weight_decay", 0.01)),
    )

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        min_ratio = min_lr / max(base_lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cos

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    guard = NonFiniteGuard(max_consecutive_bad_steps=5)
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 100)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 500)))
    best_mean_loss = float("inf")
    global_step = 0
    t_start = time.perf_counter()

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting Joint Vision+Audio LoopedT5Seq2Seq | model={model_name} | "
            f"total={p_stats['total_params']:,} | trainable={p_stats['trainable_params']:,} "
            f"({100.0 * p_stats['trainable_params'] / max(p_stats['total_params'], 1):.2f}%) | "
            f"range={model.train_loop_range} | bptt={model.bptt_steps} | "
            f"epochs={epochs} x {steps_per_epoch} ({total_steps:,} steps) | device={device}"
        )

        for epoch in range(1, epochs + 1):
            model.train()
            for _ in range(steps_per_epoch):
                global_step += 1
                step_t0 = time.perf_counter()
                is_vision = (global_step % 2) == 1
                batch = next(vis_iter) if is_vision else next(aud_iter)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                vis = batch["vision_tokens"].to(device) if batch.get("vision_tokens") is not None else None
                aud = batch["audio_tokens"].to(device) if batch.get("audio_tokens") is not None else None

                optimizer.zero_grad(set_to_none=True)
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    vision_tokens=vis,
                    audio_tokens=aud,
                    return_all_outputs=(global_step == 1 or global_step % log_every == 0),
                )
                assert out.loss is not None
                if not guard.check_loss(out.loss, context=f"step_{global_step}_joint"):
                    continue
                out.loss.backward()
                stepped, gh = guard.step_or_skip(optimizer=optimizer, model=model, max_grad_norm=1.0)
                if not stepped:
                    continue
                scheduler.step()
                step_dt = max(time.perf_counter() - step_t0, 1e-6)

                if global_step == 1 or global_step % log_every == 0 or global_step == total_steps:
                    elapsed = time.perf_counter() - t_start
                    eta = (elapsed / global_step) * max(total_steps - global_step, 0)
                    metrics: dict[str, Any] = {
                        "loss": float(out.loss.detach().item()),
                        "modality": "vision" if is_vision else "audio",
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": float(gh.total_norm),
                        "vram_mb": get_peak_vram_mb(device),
                        "samples_per_sec": float(input_ids.shape[0]) / step_dt,
                    }
                    metrics.update(out.loop_losses)
                    logger.log_metrics(step=global_step, epoch=epoch, split="train", metrics=metrics, eta_seconds=eta)

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            vr = _evaluate_at_loop_depth(model, vis_va_loader, tokenizer, device, num_loops=model.default_num_loops, max_new_tokens=10)
            ar = _evaluate_at_loop_depth(model, aud_va_loader, tokenizer, device, num_loops=model.default_num_loops, max_new_tokens=10)
            mean_val_loss = 0.5 * (vr["val_loss"] + ar["val_loss"])
            logger.log_metrics(
                step=global_step,
                epoch=epoch,
                split="val",
                metrics={
                    "loss": mean_val_loss,
                    "vision_val_loss": vr["val_loss"],
                    "vision_exact_match": vr["exact_match"],
                    "audio_val_loss": ar["val_loss"],
                    "audio_exact_match": ar["exact_match"],
                    "vram_mb": get_peak_vram_mb(device),
                },
            )
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": mean_val_loss,
                "vision_exact_match": vr["exact_match"],
                "audio_exact_match": ar["exact_match"],
                "config": config,
            }
            torch.save(ckpt, run_paths.checkpoints / "last.pt")
            if mean_val_loss < best_mean_loss:
                best_mean_loss = mean_val_loss
                torch.save(ckpt, run_paths.checkpoints / "best.pt")

        best_ckpt = torch.load(run_paths.checkpoints / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        depth_results: list[dict[str, Any]] = []
        logger.info(f"Running joint Vision+Audio loop extrapolation sweep T={eval_loops} ...")
        for t_eval in eval_loops:
            vr = _evaluate_at_loop_depth(model, vis_va_loader, tokenizer, device, num_loops=t_eval, max_new_tokens=10)
            ar = _evaluate_at_loop_depth(model, aud_va_loader, tokenizer, device, num_loops=t_eval, max_new_tokens=10)
            row = {
                "num_loops": float(t_eval),
                "vision_val_loss": vr["val_loss"],
                "vision_exact_match": vr["exact_match"],
                "audio_val_loss": ar["val_loss"],
                "audio_exact_match": ar["exact_match"],
            }
            depth_results.append(row)
            logger.info(
                f"  [T={t_eval:2d}] Vision: loss={vr['val_loss']:.4f} EM={vr['exact_match']*100:.2f}% | "
                f"Audio: loss={ar['val_loss']:.4f} EM={ar['exact_match']*100:.2f}%"
            )
        (run_paths.root / "depth_scaling.json").write_text(json.dumps(depth_results, indent=2), encoding="utf-8")
        _save_joint_depth_scaling_plot(
            depth_results,
            run_paths.plots / "depth_scaling.jpg",
            title=f"Phase 8C Joint Vision+Audio LoopedT5Seq2Seq ({model_name}) — Depth Scaling T=1..12",
            dpi=int(log_cfg.get("plot_dpi", 150)),
        )
        plotter.plot_all(logger.records)
        logger.info(
            f"Finished Joint Vision+Audio LoopedT5Seq2Seq | best_mean_val_loss={best_mean_loss:.4f} | "
            f"peak_vram_mb={get_peak_vram_mb(device):.1f}"
        )
    return {
        "run_dir": str(run_paths.root),
        "best_val_loss": best_mean_loss,
        "parameter_breakdown": p_stats,
        "depth_scaling": depth_results,
    }


def train_seq2seq(config: dict[str, Any]) -> dict[str, Any]:
    rep_cfg = config["reproducibility"]
    set_global_seed(
        seed=int(rep_cfg["seed"]),
        deterministic=bool(rep_cfg.get("deterministic", False)),
        benchmark=bool(rep_cfg.get("benchmark", True)),
    )
    device = resolve_device(str(config["compute"].get("device", "auto")))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ds_cfg = config["dataset"]
    task = str(ds_cfg.get("task", "reasoning")).strip().lower()
    m_cfg = config["model"]
    model_name = str(m_cfg.get("model_name", "t5-small"))
    local_only = bool(m_cfg.get("local_files_only", True))

    run_paths = create_run_dir(config)
    log_cfg = config["logging"]
    plotter = MetricsPlotter(
        plots_dir=run_paths.plots,
        dpi=int(log_cfg.get("plot_dpi", 150)),
        ema_alpha=float(log_cfg.get("ema_alpha", 0.15)),
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
    batch_size = int(ds_cfg.get("batch_size", 32))

    if task == "joint_v2t_a2t":
        return _train_joint_seq2seq(config, tokenizer, run_paths, plotter, device)

    if task == "flowers102_v2t":
        cache_path = REPO_ROOT / str(ds_cfg["cache_path"])
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        pool_k = int(ds_cfg.get("vision_pool", 2))
        train_ds: Dataset[Any] = FlowersV2TDataset(
            cache["train_latents"], cache["train_labels"], pool_kernel=pool_k
        )
        val_ds: Dataset[Any] = FlowersV2TDataset(
            cache["val_latents"][: int(ds_cfg.get("val_samples", 400))],
            cache["val_labels"][: int(ds_cfg.get("val_samples", 400))],
            pool_kernel=pool_k,
        )
        collate_fn = lambda b: _collate_v2t(b, tokenizer)
        max_new_tokens = 10
    elif task == "flowers102_dinov2_v2t":
        cache_path = REPO_ROOT / str(ds_cfg["cache_path"])
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        train_ds = DINOv2V2TDataset(cache["train_tokens"], cache["train_labels"])
        val_n = int(ds_cfg.get("val_samples", len(cache["val_labels"])))
        val_ds = DINOv2V2TDataset(cache["val_tokens"][:val_n], cache["val_labels"][:val_n])
        collate_fn = lambda b: _collate_v2t(b, tokenizer)
        max_new_tokens = 10
    elif task == "reasoning":
        train_ds = MultiHopReasoningDataset(
            num_samples=int(ds_cfg.get("train_samples", 4000)),
            min_hops=int(ds_cfg.get("min_hops", 3)),
            max_hops=int(ds_cfg.get("max_hops", 6)),
            mod_base=int(ds_cfg.get("mod_base", 10)),
            seed=int(rep_cfg["seed"]),
        )
        val_ds = MultiHopReasoningDataset(
            num_samples=int(ds_cfg.get("val_samples", 400)),
            min_hops=int(ds_cfg.get("min_hops", 3)),
            max_hops=int(ds_cfg.get("max_hops", 6)),
            mod_base=int(ds_cfg.get("mod_base", 10)),
            seed=int(rep_cfg["seed"]) + 10_000,
        )
        collate_fn = lambda b: _collate_text(b, tokenizer)
        max_new_tokens = 6
    else:
        raise ValueError(f"Unsupported seq2seq task '{task}'. Expected 'reasoning' or 'flowers102_v2t'.")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = LoopedT5Seq2Seq.from_config(config).to(device)
    p_stats = model.parameter_breakdown()

    tr_cfg = config["training"]
    epochs = int(tr_cfg.get("epochs", 6))
    base_lr = float(tr_cfg.get("lr", 5e-4))
    min_lr = float(tr_cfg.get("min_lr", 2e-5))
    warmup_steps = int(tr_cfg.get("warmup_steps", 60))
    eval_loops = [int(x) for x in tr_cfg.get("eval_loops", [1, 2, 4, 6, 8])]

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=base_lr, weight_decay=float(tr_cfg.get("weight_decay", 0.01))
    )
    total_steps = max(1, epochs * len(train_loader))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        min_ratio = min_lr / max(base_lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cos

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    num_cfg = config.get("numerics", {})
    guard = NonFiniteGuard(max_consecutive_bad_steps=int(num_cfg.get("max_consecutive_non_finite_steps", 5)))
    max_grad_norm = float(num_cfg.get("max_grad_norm", 1.0))
    log_every = max(1, int(log_cfg.get("log_every_n_steps", 50)))
    plot_every = max(1, int(log_cfg.get("plot_every_n_steps", 200)))

    best_val_loss = float("inf")
    global_step = 0
    t_start = time.perf_counter()

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Starting LoopedT5Seq2Seq | task={task} | model={model_name} | "
            f"total={p_stats['total_params']:,} | trainable={p_stats['trainable_params']:,} "
            f"({100.0 * p_stats['trainable_params'] / max(p_stats['total_params'], 1):.2f}%) | "
            f"T={model.default_num_loops} | range={model.train_loop_range} | bptt={model.bptt_steps} | "
            f"epochs={epochs} ({total_steps:,} steps) | device={device}"
        )

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                global_step += 1
                step_t0 = time.perf_counter()
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                vis = batch["vision_tokens"].to(device) if batch["vision_tokens"] is not None else None

                optimizer.zero_grad(set_to_none=True)
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    vision_tokens=vis,
                    return_all_outputs=(global_step == 1 or global_step % log_every == 0),
                )
                assert out.loss is not None
                if not guard.check_loss(out.loss, context=f"step_{global_step}_seq2seq_loss"):
                    continue
                out.loss.backward()
                stepped, gh = guard.step_or_skip(
                    optimizer=optimizer,
                    model=model,
                    max_grad_norm=max_grad_norm,
                )
                if not stepped:
                    continue
                scheduler.step()
                step_dt = max(time.perf_counter() - step_t0, 1e-6)

                if global_step == 1 or global_step % log_every == 0 or global_step == total_steps:
                    elapsed = time.perf_counter() - t_start
                    eta = (elapsed / global_step) * max(total_steps - global_step, 0)
                    metrics: dict[str, Any] = {
                        "loss": float(out.loss.detach().item()),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": float(gh.total_norm),
                        "vram_mb": get_peak_vram_mb(device),
                        "samples_per_sec": float(input_ids.shape[0]) / step_dt,
                        "loops_used": float(out.num_loops_used),
                    }
                    metrics.update(out.loop_losses)
                    logger.log_metrics(step=global_step, epoch=epoch, split="train", metrics=metrics, eta_seconds=eta)

                if global_step % plot_every == 0:
                    plotter.plot_all(logger.records)

            # Per-epoch validation at default_num_loops + per-loop loss diagnostics
            val_res = _evaluate_at_loop_depth(
                model, val_loader, tokenizer, device, num_loops=model.default_num_loops, max_new_tokens=max_new_tokens
            )
            # Also log per-loop val loss on 1 batch for plots/per_loop_loss.jpg
            first_batch = next(iter(val_loader))
            with torch.no_grad():
                v_out = model(
                    input_ids=first_batch["input_ids"].to(device),
                    attention_mask=first_batch["attention_mask"].to(device),
                    labels=first_batch["labels"].to(device),
                    vision_tokens=(
                        first_batch["vision_tokens"].to(device)
                        if first_batch["vision_tokens"] is not None
                        else None
                    ),
                    num_loops=model.default_num_loops,
                    return_all_outputs=True,
                )
            val_metrics: dict[str, Any] = {
                "loss": val_res["val_loss"],
                "exact_match": val_res["exact_match"],
                "vram_mb": get_peak_vram_mb(device),
            }
            val_metrics.update(v_out.loop_losses)
            logger.log_metrics(step=global_step, epoch=epoch, split="val", metrics=val_metrics)

            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_res["val_loss"],
                "exact_match": val_res["exact_match"],
                "config": config,
            }
            torch.save(ckpt, run_paths.checkpoints / "last.pt")
            if val_res["val_loss"] < best_val_loss:
                best_val_loss = val_res["val_loss"]
                torch.save(ckpt, run_paths.checkpoints / "best.pt")

        # Final test-time loop depth extrapolation sweep!
        best_ckpt = torch.load(run_paths.checkpoints / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        depth_results: list[dict[str, Any]] = []
        logger.info(f"Running test-time loop extrapolation sweep across T={eval_loops} ...")
        for t_eval in eval_loops:
            r = _evaluate_at_loop_depth(
                model, val_loader, tokenizer, device, num_loops=t_eval, max_new_tokens=max_new_tokens
            )
            depth_results.append(r)
            logger.info(
                f"  [T={t_eval}] val_loss={r['val_loss']:.4f} | "
                f"exact_match={r['exact_match'] * 100.0:.2f}% | latency={r['latency_s']:.2f}s"
            )
        (run_paths.root / "depth_scaling.json").write_text(
            json.dumps(depth_results, indent=2), encoding="utf-8"
        )
        _save_depth_scaling_plot(
            depth_results,
            run_paths.plots / "depth_scaling.jpg",
            title=f"LoopedT5Seq2Seq ({model_name}, {task}) — Test-Time Loop Extrapolation",
            dpi=int(log_cfg.get("plot_dpi", 150)),
        )
        plotter.plot_all(logger.records)
        logger.info(
            f"Finished LoopedT5Seq2Seq ({task}) | best_val_loss={best_val_loss:.4f} | "
            f"peak_vram_mb={get_peak_vram_mb(device):.1f}"
        )

    return {
        "run_dir": str(run_paths.root),
        "best_val_loss": best_val_loss,
        "parameter_breakdown": p_stats,
        "depth_scaling": depth_results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Multi-Modal LoopedT5Seq2Seq.")
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs" / "phase8_looped_t5_seq2seq.yaml"
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        choices=("reasoning", "flowers102_v2t", "flowers102_dinov2_v2t", "joint_v2t_a2t"),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args(argv)

    base_cfg = REPO_ROOT / "configs" / "base.yaml"
    cfg = load_config(args.config, base_config_path=base_cfg if base_cfg.is_file() else None)
    if args.task is not None:
        cfg["dataset"]["task"] = args.task
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.run_name is not None:
        cfg["experiment"]["run_name"] = args.run_name
    train_seq2seq(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
