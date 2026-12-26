"""Offline VAE Latent Cache Builder for Latent-Space AetherLoop.

Encodes open-source RGB datasets (default: ``flowers102`` at ``128x128``) ONCE
through a frozen pretrained open-source VAE (``stabilityai/sd-vae-ft-mse``)
and caches compact ``float16`` latents under ``data/latents/`` (git-ignored).

At ``128x128`` RGB -> ``16x16x4`` latents (12x spatial compression), training
our weight-tied ``IterativeUNet-FM`` in latent space is dramatically faster and
decodes into sharp petals/textures instead of raw RGB blobs.

Usage:
    python scripts/cache_vae_latents.py --dataset flowers102 --image-size 128
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import RGBImageGenDataset, denormalize_rgb  # noqa: E402
from src.utils import resolve_device  # noqa: E402


@torch.no_grad()
def _encode_split(
    vae: torch.nn.Module,
    dataset: RGBImageGenDataset,
    device: torch.device,
    batch_size: int = 32,
    include_flip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    scaling = float(getattr(vae.config, "scaling_factor", 0.18215))  # type: ignore[union-attr]
    latents_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []

    for batch in loader:
        imgs = batch["image"].to(device, dtype=torch.float16)  # [-1, 1]
        lbls = batch["label"].long()
        # Use deterministic posterior mean for clean, low-variance latent cache
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            z = vae.encode(imgs).latent_dist.mean * scaling  # type: ignore[operator]
        latents_list.append(z.half().cpu())
        labels_list.append(lbls)

        if include_flip:
            imgs_flip = torch.flip(imgs, dims=[3])
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                zf = vae.encode(imgs_flip).latent_dist.mean * scaling  # type: ignore[operator]
            latents_list.append(zf.half().cpu())
            labels_list.append(lbls)

    return torch.cat(latents_list, dim=0), torch.cat(labels_list, dim=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-cache frozen SD-VAE latents.")
    parser.add_argument("--dataset", choices=("flowers102", "cifar10"), default="flowers102")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--vae-model", type=str, default="stabilityai/sd-vae-ft-mse")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    from diffusers import AutoencoderKL

    t0 = time.perf_counter()
    device = resolve_device("auto")
    print(f"Loading frozen VAE: {args.vae_model} on {device} ...")
    vae = AutoencoderKL.from_pretrained(args.vae_model, torch_dtype=torch.float16).to(device).eval()
    for p in vae.parameters():
        p.requires_grad = False

    if args.dataset == "flowers102":
        # Standard generative split: test (6,149) for train, val (1,020) for val
        train_ds = RGBImageGenDataset(
            source="flowers102",
            data_root="data",
            split="train",
            split_override="test",
            image_size=args.image_size,
            horizontal_flip=False,
        )
        # Include official 1,020 train images inside training pool too (7,169 total!)
        extra_ds = RGBImageGenDataset(
            source="flowers102",
            data_root="data",
            split="train",
            split_override="train",
            image_size=args.image_size,
            horizontal_flip=False,
        )
        val_ds = RGBImageGenDataset(
            source="flowers102",
            data_root="data",
            split="val",
            split_override="val",
            image_size=args.image_size,
            horizontal_flip=False,
        )
        print(f"Encoding Flowers-102 ({len(train_ds)}+{len(extra_ds)} train x2 flips, {len(val_ds)} val) @ {args.image_size}px ...")
        z_tr1, y_tr1 = _encode_split(vae, train_ds, device, args.batch_size, include_flip=True)
        z_tr2, y_tr2 = _encode_split(vae, extra_ds, device, args.batch_size, include_flip=True)
        z_train = torch.cat([z_tr1, z_tr2], dim=0)
        y_train = torch.cat([y_tr1, y_tr2], dim=0)
        z_val, y_val = _encode_split(vae, val_ds, device, args.batch_size, include_flip=False)
        num_classes = 102
    else:
        train_ds = RGBImageGenDataset(
            source="cifar10",
            data_root="data",
            split="train",
            image_size=args.image_size,
            horizontal_flip=False,
        )
        val_ds = RGBImageGenDataset(
            source="cifar10",
            data_root="data",
            split="val",
            image_size=args.image_size,
            horizontal_flip=False,
        )
        print(f"Encoding CIFAR-10 ({len(train_ds)} train, {len(val_ds)} val) @ {args.image_size}px ...")
        z_train, y_train = _encode_split(vae, train_ds, device, args.batch_size, include_flip=False)
        z_val, y_val = _encode_split(vae, val_ds, device, args.batch_size, include_flip=False)
        num_classes = 10

    # Grab 1 real image per first 10 classes for visual audit strips
    real_by_cls: dict[int, torch.Tensor] = {}
    for i in range(len(val_ds)):
        item = val_ds[i]
        lbl = int(item["label"].item())
        if lbl < 10 and lbl not in real_by_cls:
            real_by_cls[lbl] = denormalize_rgb(item["image"]).half()
        if len(real_by_cls) == 10:
            break
    real_panel = torch.stack([real_by_cls[c] for c in sorted(real_by_cls)])

    out_dir = REPO_ROOT / "data" / "latents"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.dataset}_{args.image_size}_sdvae.pt"
    scaling = float(getattr(vae.config, "scaling_factor", 0.18215))

    payload = {
        "dataset": args.dataset,
        "image_size": args.image_size,
        "latent_size": int(z_train.shape[-1]),
        "latent_channels": int(z_train.shape[1]),
        "num_classes": num_classes,
        "vae_model": args.vae_model,
        "scaling_factor": scaling,
        "train_latents": z_train,
        "train_labels": y_train,
        "val_latents": z_val,
        "val_labels": y_val,
        "real_panel_01": real_panel,
    }
    torch.save(payload, out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    z_f = z_train.float()
    print(
        f"Saved {out_path} ({mb:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
        f"train={tuple(z_train.shape)} val={tuple(z_val.shape)} | "
        f"mean={z_f.mean():.4f} std={z_f.std():.4f} min={z_f.min():.2f} max={z_f.max():.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
