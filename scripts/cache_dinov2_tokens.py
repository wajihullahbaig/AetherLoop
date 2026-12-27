"""Offline Frozen DINOv2-Small Token Cache Builder for Multi-Modal LoopedT5Seq2Seq.

Extracts compact semantic vision token sequences ``[17, 384]`` = ``[CLS (1), 4x4 patch grid (16)]``
from real open-source Oxford Flowers-102 using frozen ``vit_small_patch14_dinov2.lvd142m``
and caches them as ``float16`` under ``data/latents/flowers102_dinov2s_tokens.pt``.

Usage:
    python scripts/cache_dinov2_tokens.py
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

from src.data import RGBImageGenDataset  # noqa: E402
from src.priors import FrozenDINOv2Teacher  # noqa: E402
from src.utils import resolve_device  # noqa: E402


@torch.no_grad()
def _extract_split(
    teacher: FrozenDINOv2Teacher,
    dataset: RGBImageGenDataset,
    device: torch.device,
    batch_size: int = 64,
    grid_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    tok_chunks: list[torch.Tensor] = []
    lbl_chunks: list[torch.Tensor] = []
    for batch in loader:
        imgs = batch["image"].to(device)
        cls_tok = teacher.extract_cls(imgs).unsqueeze(1)  # [B, 1, 384]
        patch_grid = teacher.extract_patch_grid(imgs, target_grid=(grid_size, grid_size))  # [B, 384, G, G]
        patch_toks = patch_grid.flatten(2).transpose(1, 2)  # [B, G*G, 384]
        combined = torch.cat([cls_tok, patch_toks], dim=1).half().cpu()  # [B, 1+G*G, 384]
        tok_chunks.append(combined)
        lbl_chunks.append(batch["label"].long())
    return torch.cat(tok_chunks, dim=0), torch.cat(lbl_chunks, dim=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-cache Flowers-102 DINOv2-Small vision tokens.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grid-size", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = resolve_device("auto")
    print(f"Loading frozen DINOv2-Small on {device} ...")
    teacher = FrozenDINOv2Teacher(model_name="vit_small_patch14_dinov2.lvd142m", img_size=224).to(device)

    train_ds = RGBImageGenDataset(source="flowers102", data_root="data", split="train", split_override="test", image_size=224, horizontal_flip=False)
    extra_ds = RGBImageGenDataset(source="flowers102", data_root="data", split="train", split_override="train", image_size=224, horizontal_flip=False)
    val_ds = RGBImageGenDataset(source="flowers102", data_root="data", split="val", split_override="val", image_size=224, horizontal_flip=False)

    print(f"Extracting tokens for {len(train_ds)}+{len(extra_ds)} train, {len(val_ds)} val ...")
    t1, y1 = _extract_split(teacher, train_ds, device, args.batch_size, args.grid_size)
    t2, y2 = _extract_split(teacher, extra_ds, device, args.batch_size, args.grid_size)
    train_tokens = torch.cat([t1, t2], dim=0)
    train_labels = torch.cat([y1, y2], dim=0)
    val_tokens, val_labels = _extract_split(teacher, val_ds, device, args.batch_size, args.grid_size)

    out_dir = REPO_ROOT / "data" / "latents"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "flowers102_dinov2s_tokens.pt"
    torch.save(
        {
            "dataset": "flowers102",
            "teacher_model": "vit_small_patch14_dinov2.lvd142m",
            "embed_dim": int(train_tokens.shape[-1]),
            "num_tokens": int(train_tokens.shape[1]),
            "num_classes": 102,
            "train_tokens": train_tokens,
            "train_labels": train_labels,
            "val_tokens": val_tokens,
            "val_labels": val_labels,
        },
        out_path,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved {out_path} ({mb:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
        f"train={tuple(train_tokens.shape)} val={tuple(val_tokens.shape)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
