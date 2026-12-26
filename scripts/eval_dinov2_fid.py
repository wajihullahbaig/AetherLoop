"""Compute real semantic DINOv2-FID across all saved Phase 3 CIFAR-10 checkpoints.

Replaces the blind 4x4 avg-pooled RGB proxy FID with true Fréchet Distance on
frozen ``vit_small_patch14_dinov2.lvd142m`` global CLS embeddings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import RGBImageGenDataset, denormalize_rgb  # noqa: E402
from src.models import ImageLoopDiT, IterativeUNetFM, LoopedUNetFM  # noqa: E402
from src.priors import FrozenDINOv2Teacher, SobelFilter, compute_dinov2_fid  # noqa: E402
from src.utils import amp_autocast, resolve_device, set_global_seed  # noqa: E402

CHECKPOINTS: list[tuple[str, str, str]] = [
    (
        "P3 ImageLoop-DiT Base (2.63M)",
        "dit",
        "outputs/phase3_image_loop_dit/imageloop_dit_cifar10_t4_20261225_181212/checkpoints/best.pt",
    ),
    (
        "P3 ImageLoop-DiT Deep (5.90M)",
        "dit",
        "outputs/phase3_image_loop_dit_deep/imageloop_dit_cifar10_fp16_20261225_200404/checkpoints/best.pt",
    ),
    (
        "P3B LoopedUNet-FM (5.94M)",
        "unet",
        "outputs/phase3_looped_unet_fm/looped_unet_cifar10_fp16_20261226_090314/checkpoints/best.pt",
    ),
    (
        "P3C IterativeUNet-FM (3.44M)",
        "iter_unet",
        "outputs/phase3_iterative_unet_fm/iter_unet_cifar10_fp16_20261226_102109/checkpoints/best.pt",
    ),
]


@torch.no_grad()
def evaluate_all(num_samples: int = 200, num_steps: int = 32, cfg_scale: float = 1.5) -> list[dict[str, Any]]:
    set_global_seed(42)
    device = resolve_device("auto")
    teacher = FrozenDINOv2Teacher(img_size=224).to(device)
    sobel = SobelFilter().to(device)

    val_ds = RGBImageGenDataset(source="cifar10", data_root="data", split="val", max_samples=num_samples)
    real_m11 = torch.stack([val_ds[i]["image"] for i in range(num_samples)])
    real_edge = float(sobel(denormalize_rgb(real_m11.to(device)))[:, 2].mean().item())

    labels = torch.arange(num_samples, device=device) % 10
    noise = torch.randn(
        (num_samples, 3, 32, 32),
        generator=torch.Generator(device="cpu").manual_seed(2026),
    ).to(device)

    results: list[dict[str, Any]] = []
    print(f"\n{'Model':<32} | {'Params':>9} | {'DINOv2-FID v':>12} | {'SharpRatio (~1.0)':>17}")
    print("-" * 80)

    # Include any completed Phase 3D REPA run automatically
    repa_ckpts = sorted(
        (REPO_ROOT / "outputs" / "phase3_repa_iterative_unet").glob("*/checkpoints/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    entries = list(CHECKPOINTS)
    if repa_ckpts:
        entries.append(("P3D IterativeUNet+REPA (3.44M)", "iter_unet", str(repa_ckpts[0].relative_to(REPO_ROOT))))

    for name, kind, rel_path in entries:
        ckpt_path = REPO_ROOT / rel_path
        if not ckpt_path.is_file():
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        if kind == "dit":
            model: Any = ImageLoopDiT.from_config(cfg).to(device)
        elif kind == "unet":
            model = LoopedUNetFM.from_config(cfg).to(device)
        else:
            model = IterativeUNetFM.from_config(cfg).to(device)
        model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["model_state_dict"])
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        gen_chunks: list[torch.Tensor] = []
        bs = 50
        for i in range(0, num_samples, bs):
            with amp_autocast(device, "float16"):
                g = model.sample(
                    labels[i : i + bs],
                    num_steps=num_steps,
                    cfg_scale=cfg_scale,
                    sampler="heun",
                    noise=noise[i : i + bs],
                )
            gen_chunks.append(g.float().cpu())
        gen_m11 = torch.cat(gen_chunks, dim=0)

        dinov2_fid = compute_dinov2_fid(teacher, real_m11, gen_m11, batch_size=32)
        gen_edge = float(sobel(denormalize_rgb(gen_m11.to(device)))[:, 2].mean().item())
        sharp_ratio = gen_edge / max(real_edge, 1e-6)

        row = {
            "model": name,
            "params": n_params,
            "dinov2_fid": dinov2_fid,
            "sharpness_ratio": sharp_ratio,
            "ckpt": rel_path,
        }
        results.append(row)
        print(f"{name:<32} | {n_params:>9,} | {dinov2_fid:>12.4f} | {sharp_ratio:>17.4f}")

    out_json = REPO_ROOT / "outputs" / "dinov2_fid_leaderboard.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved leaderboard: {out_json}")
    return results


@torch.no_grad()
def evaluate_flowers102(num_samples: int = 128, num_steps: int = 32, cfg_scale: float = 1.5) -> list[dict[str, Any]]:
    """Compute apple-to-apple N-sample DINOv2-FID across Phase 3E Flowers-102 checkpoints."""
    set_global_seed(42)
    device = resolve_device("auto")
    teacher = FrozenDINOv2Teacher(img_size=224).to(device)
    sobel = SobelFilter().to(device)

    val_ds = RGBImageGenDataset(
        source="flowers102",
        data_root="data",
        split="val",
        image_size=64,
        max_samples=num_samples,
        split_override="val",
    )
    real_m11 = torch.stack([val_ds[i]["image"] for i in range(len(val_ds))])
    real_edge = float(sobel(denormalize_rgb(real_m11.to(device)))[:, 2].mean().item())

    n_gen = len(real_m11)
    labels = torch.arange(n_gen, device=device) % 102
    noise = torch.randn(
        (n_gen, 3, 64, 64),
        generator=torch.Generator(device="cpu").manual_seed(2026),
    ).to(device)

    runs_root = REPO_ROOT / "outputs" / "phase3e_flowers102"
    entries: list[tuple[str, Path]] = []
    for tag, pattern in (
        ("P3E-A Flowers64 No-REPA", "*norepa*/checkpoints/best.pt"),
        ("P3E-B Flowers64 +DINOv2-REPA", "*_repa_*/checkpoints/best.pt"),
    ):
        found = sorted(runs_root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        if found:
            entries.append((tag, found[0]))

    results: list[dict[str, Any]] = []
    print(f"\n{'Model':<32} | {'Params':>9} | {'DINOv2-FID v':>12} | {'SharpRatio (~1.0)':>17}")
    print("-" * 80)
    for name, ckpt_path in entries:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        model = IterativeUNetFM.from_config(cfg).to(device)
        model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["model_state_dict"])
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        gen_chunks: list[torch.Tensor] = []
        bs = 32
        for i in range(0, n_gen, bs):
            with amp_autocast(device, "float16"):
                g = model.sample(
                    labels[i : i + bs],
                    num_steps=num_steps,
                    cfg_scale=cfg_scale,
                    sampler="heun",
                    noise=noise[i : i + bs],
                )
            gen_chunks.append(g.float().cpu())
        gen_m11 = torch.cat(gen_chunks, dim=0)

        dinov2_fid = compute_dinov2_fid(teacher, real_m11, gen_m11, batch_size=32)
        gen_edge = float(sobel(denormalize_rgb(gen_m11.to(device)))[:, 2].mean().item())
        sharp_ratio = gen_edge / max(real_edge, 1e-6)
        rel_path = str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/")

        row = {
            "model": name,
            "params": n_params,
            "dinov2_fid": dinov2_fid,
            "sharpness_ratio": sharp_ratio,
            "val_loss": float(ckpt.get("val_loss", 0.0)),
            "ckpt": rel_path,
        }
        results.append(row)
        print(f"{name:<32} | {n_params:>9,} | {dinov2_fid:>12.4f} | {sharp_ratio:>17.4f}")

    out_json = REPO_ROOT / "outputs" / "flowers102_dinov2_fid.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Flowers-102 leaderboard: {out_json}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate real semantic DINOv2-FID.")
    parser.add_argument("--dataset", choices=("cifar10", "flowers102"), default="cifar10")
    parser.add_argument("--num-samples", type=int, default=None)
    args = parser.parse_args()
    if args.dataset == "flowers102":
        evaluate_flowers102(num_samples=args.num_samples or 128)
    else:
        evaluate_all(num_samples=args.num_samples or 200)
