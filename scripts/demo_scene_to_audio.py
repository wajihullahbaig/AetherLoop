"""Phase 5.2 Capstone Demo: Visual-Scene-to-Audio Cross-Modal Pipeline.

Chains two trained AetherLoop recurrent-depth models:
  1. Phase 3 ``ImageLoopDiT`` (CIFAR-10 RGB scene generation)
  2. Frozen classical ``VisionPriorExtractor`` (luminance + Sobel edge energy)
  3. Phase 4 ``AudioLoopDiT`` (HPSS-anchored log-Mel spectrogram generation)

The classical edge/luminance energy extracted from each generated RGB scene
modulates the acoustic CFG sharpness while a semantic scene-to-sound mapping
selects the matching soundscape class. Logs metrics and exports high-DPI JPG
storyboard & loop-refinement artifacts under ``outputs/phase5_capstone/``.

Usage:
    python scripts/demo_scene_to_audio.py
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import SYNTHETIC_AUDIO_CLASSES, denormalize_rgb  # noqa: E402
from src.models import AudioLoopDiT, ImageLoopDiT  # noqa: E402
from src.priors import SobelFilter  # noqa: E402
from src.utils import (  # noqa: E402
    ExperimentLogger,
    amp_autocast,
    create_run_dir,
    get_peak_vram_mb,
    load_yaml,
    resolve_device,
    set_global_seed,
)

CIFAR10_CLASS_NAMES: tuple[str, ...] = (
    "airplane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

# Semantic CIFAR-10 visual scene -> AudioLoopDiT acoustic class mapping
# SYNTHETIC_AUDIO_CLASSES = (
#   0: sine_chord, 1: chirp_up, 2: chirp_down, 3: kick_pulse,
#   4: hihat_burst, 5: arpeggio, 6: vibrato_pad, 7: drum_groove
# )
SCENE_TO_AUDIO_MAP: dict[int, int] = {
    0: 2,  # airplane  -> chirp_down (flyby doppler sweep)
    1: 7,  # car       -> drum_groove (engine pulse + road noise)
    2: 1,  # bird      -> chirp_up (ascending call)
    3: 6,  # cat       -> vibrato_pad (warm modulated tone)
    4: 0,  # deer      -> sine_chord (calm forest triad)
    5: 5,  # dog       -> arpeggio (lively stepped bark pattern)
    6: 3,  # frog      -> kick_pulse (rhythmic low croak pulse)
    7: 4,  # horse     -> hihat_burst (percussive gallop transients)
    8: 6,  # ship      -> vibrato_pad (low sustained foghorn pad)
    9: 3,  # truck     -> kick_pulse (heavy diesel thump)
}


def _find_latest_checkpoint(phase_dir: Path) -> Path:
    """Locate the most recent ``checkpoints/best.pt`` under ``phase_dir``."""
    if not phase_dir.is_dir():
        raise FileNotFoundError(f"Phase output directory not found: {phase_dir}")
    candidates = sorted(
        phase_dir.glob("*/checkpoints/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No checkpoints/best.pt found under {phase_dir}")
    return candidates[0]


def _load_image_model(ckpt_path: Path, device: torch.device) -> tuple[ImageLoopDiT, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = ImageLoopDiT.from_config(cfg, prior_channels=0).to(device)
    state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def _load_audio_model(ckpt_path: Path, device: torch.device) -> tuple[AudioLoopDiT, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = AudioLoopDiT.from_config(cfg).to(device)
    state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def save_scene_to_audio_storyboard(
    images_01: torch.Tensor,
    sobel_maps: torch.Tensor,
    mels: torch.Tensor,
    image_labels: Sequence[int],
    audio_labels: Sequence[int],
    edge_energies: Sequence[float],
    cfg_scales: Sequence[float],
    output_path: Path,
    dpi: int = 150,
) -> Path:
    """Render 3-row storyboard: Generated RGB Scene | Sobel Prior | Generated Mel Spectrogram."""
    n = images_01.shape[0]
    fig, axes = plt.subplots(3, n, figsize=(max(2.3 * n, 9.0), 6.8))
    if n == 1:
        axes = axes.reshape(3, 1)

    for i in range(n):
        img = images_01[i].permute(1, 2, 0).clamp(0.0, 1.0).numpy()
        sob = sobel_maps[i].numpy()
        mel = mels[i, 0].numpy()

        vis_name = CIFAR10_CLASS_NAMES[image_labels[i] % len(CIFAR10_CLASS_NAMES)]
        aud_name = SYNTHETIC_AUDIO_CLASSES[audio_labels[i] % len(SYNTHETIC_AUDIO_CLASSES)]

        axes[0, i].imshow(img)
        axes[0, i].set_title(f"{vis_name}", fontsize=9.5, fontweight="bold")
        axes[0, i].axis("off")

        axes[1, i].imshow(sob, cmap="inferno")
        axes[1, i].set_title(f"Sobel E={edge_energies[i]:.2f}", fontsize=8.5)
        axes[1, i].axis("off")

        axes[2, i].imshow(mel, cmap="magma", origin="lower", aspect="auto")
        axes[2, i].set_title(f"{aud_name}\ncfg={cfg_scales[i]:.2f}", fontsize=8.5)
        axes[2, i].axis("off")

    axes[0, 0].set_ylabel("Scene\n(Phase 3)", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("Prior\n(Sobel)", fontsize=9, fontweight="bold")
    axes[2, 0].set_ylabel("Audio Mel\n(Phase 4)", fontsize=9, fontweight="bold")

    fig.suptitle(
        "Phase 5.2 Capstone — Visual-Scene-to-Audio Pipeline (ImageLoop-DiT -> Prior Bridge -> AudioLoop-DiT)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def save_audio_loop_strip(
    loop_mels: Sequence[torch.Tensor],
    sample_idx: int,
    scene_name: str,
    audio_name: str,
    output_path: Path,
    dpi: int = 150,
) -> Path:
    """Export per-loop spectrogram refinement progression (k = 1..T) for one scene."""
    t_steps = len(loop_mels)
    fig, axes = plt.subplots(1, t_steps, figsize=(max(2.6 * t_steps, 8.0), 2.8))
    if t_steps == 1:
        axes = [axes]
    for k, mel_batch in enumerate(loop_mels, start=1):
        axes[k - 1].imshow(mel_batch[sample_idx, 0].numpy(), cmap="magma", origin="lower", aspect="auto")
        axes[k - 1].set_title(f"Loop k={k}/{t_steps}", fontsize=9.5, fontweight="bold")
        axes[k - 1].axis("off")
    fig.suptitle(
        f"Phase 5.2 AudioLoop-DiT Per-Loop Refinement — '{scene_name}' -> '{audio_name}'",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="jpeg", dpi=int(dpi), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


@torch.no_grad()
def run_scene_to_audio_demo(
    image_ckpt: Path | None = None,
    audio_ckpt: Path | None = None,
    scene_classes: Sequence[int] = (0, 2, 1, 5, 6, 7),
    num_steps: int = 20,
    seed: int = 42,
    output_root: Path = REPO_ROOT / "outputs",
    dpi: int = 150,
) -> dict[str, Any]:
    """Execute the Phase 5.2 Visual-Scene-to-Audio pipeline and save all artifacts."""
    set_global_seed(seed=seed, deterministic=False, benchmark=True)
    device = resolve_device("auto")
    precision = "bfloat16" if device.type == "cuda" else "float32"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    img_ckpt_path = image_ckpt or _find_latest_checkpoint(output_root / "phase3_image_loop_dit")
    aud_ckpt_path = audio_ckpt or _find_latest_checkpoint(output_root / "phase4_audio_loop")

    img_model, img_cfg = _load_image_model(img_ckpt_path, device)
    aud_model, aud_cfg = _load_audio_model(aud_ckpt_path, device)

    run_config: dict[str, Any] = {
        "experiment": {
            "phase": "phase5_capstone",
            "run_name": "scene_to_audio",
            "output_root": str(output_root),
        },
        "reproducibility": {"seed": seed},
        "compute": {"device": str(device), "precision": precision},
        "pipeline": {
            "image_ckpt": str(img_ckpt_path),
            "audio_ckpt": str(aud_ckpt_path),
            "scene_classes": list(scene_classes),
            "num_steps": int(num_steps),
        },
        "image_model_summary": {
            "num_loops": img_model.default_num_loops,
            "image_size": img_model.image_size,
            "source": img_cfg.get("dataset", {}).get("source", "cifar10"),
        },
        "audio_model_summary": {
            "num_loops": aud_model.default_num_loops,
            "mel_bins": aud_model.mel_bins,
            "time_frames": aud_model.time_frames,
            "use_hpss_anchor": aud_model.use_hpss_anchor,
        },
    }
    run_paths = create_run_dir(run_config)

    sobel_filter = SobelFilter().to(device)

    img_labels = torch.tensor(list(scene_classes), dtype=torch.long, device=device) % img_model.num_classes
    aud_label_list = [SCENE_TO_AUDIO_MAP.get(int(c), int(c) % aud_model.num_classes) for c in img_labels.tolist()]
    aud_labels = torch.tensor(aud_label_list, dtype=torch.long, device=device)

    with ExperimentLogger(run_paths, console=True) as logger:
        logger.info(
            f"Phase 5.2 Visual-Scene-to-Audio | scenes={len(scene_classes)} | "
            f"image_ckpt={img_ckpt_path.name} | audio_ckpt={aud_ckpt_path.name} | device={device}"
        )

        # Stage 1: Generate RGB scenes with Phase 3 ImageLoop-DiT
        t0 = time.perf_counter()
        with amp_autocast(device, precision):
            scenes_m11 = img_model.sample(
                img_labels,
                num_steps=num_steps,
                cfg_scale=float(img_cfg.get("training", {}).get("cfg_scale", 2.0)),
            )
        img_ms = (time.perf_counter() - t0) * 1000.0
        scenes_01 = denormalize_rgb(scenes_m11.float())

        # Stage 2: Extract classical Sobel/luminance scene energy via SobelFilter
        sobel_out = sobel_filter(scenes_01)  # [B, 3, H, W] -> [gx, gy, mag]
        sobel_mag = sobel_out[:, 2, :, :].clamp(min=0.0)
        luma = 0.2989 * scenes_01[:, 0] + 0.5870 * scenes_01[:, 1] + 0.1140 * scenes_01[:, 2]

        edge_energies = sobel_mag.mean(dim=(1, 2)).cpu().tolist()
        mean_luma = float(luma.mean().item())
        mean_edge = float(sobel_mag.mean().item())

        # Modulate AudioLoopDiT CFG scale smoothly across [1.5, 2.8] from edge energy.
        cfg_scales = [max(1.5, min(2.8, 1.4 + 12.0 * e)) for e in edge_energies]

        # Stage 3: Synthesize soundscape Mel spectrograms with Phase 4 AudioLoop-DiT
        t1 = time.perf_counter()
        gen_mels_list: list[torch.Tensor] = []
        first_loop_prog: list[torch.Tensor] = []
        for idx in range(len(scene_classes)):
            lbl_i = aud_labels[idx : idx + 1]
            with amp_autocast(device, precision):
                if idx == 0:
                    mel_i, prog_i = aud_model.sample_with_loop_progression(
                        lbl_i, num_steps=num_steps, cfg_scale=cfg_scales[idx]
                    )
                    first_loop_prog = prog_i
                else:
                    mel_i = aud_model.sample(
                        lbl_i, num_steps=num_steps, cfg_scale=cfg_scales[idx]
                    )
            gen_mels_list.append(mel_i.float().cpu())
        aud_ms = (time.perf_counter() - t1) * 1000.0
        gen_mels = torch.cat(gen_mels_list, dim=0)
        audio_energy = float(gen_mels.std().item())

        storyboard_path = save_scene_to_audio_storyboard(
            images_01=scenes_01.cpu(),
            sobel_maps=sobel_mag.cpu(),
            mels=gen_mels,
            image_labels=img_labels.cpu().tolist(),
            audio_labels=aud_label_list,
            edge_energies=edge_energies,
            cfg_scales=cfg_scales,
            output_path=run_paths.plots / "scene_to_audio_storyboard.jpg",
            dpi=dpi,
        )
        loop_strip_path = save_audio_loop_strip(
            loop_mels=first_loop_prog,
            sample_idx=0,
            scene_name=CIFAR10_CLASS_NAMES[int(img_labels[0].item())],
            audio_name=SYNTHETIC_AUDIO_CLASSES[aud_label_list[0]],
            output_path=run_paths.plots / "audio_loop_refinement.jpg",
            dpi=dpi,
        )

        metrics = {
            "num_scenes": len(scene_classes),
            "scene_mean_luma": mean_luma,
            "scene_edge_energy": mean_edge,
            "audio_spec_std": audio_energy,
            "image_gen_ms": img_ms,
            "audio_gen_ms": aud_ms,
            "total_pipeline_ms": img_ms + aud_ms,
            "vram_mb": get_peak_vram_mb(device),
        }
        logger.log_metrics(step=1, epoch=1, split="eval", metrics=metrics)
        logger.info(f"Saved storyboard: {storyboard_path}")
        logger.info(f"Saved audio loop refinement strip: {loop_strip_path}")

    return {
        "run_dir": str(run_paths.root),
        "storyboard_path": str(storyboard_path),
        "loop_strip_path": str(loop_strip_path),
        "metrics": metrics,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5.2 Visual-Scene-to-Audio Capstone Demo.")
    parser.add_argument("--image-ckpt", type=Path, default=None, help="Path to Phase 3 best.pt.")
    parser.add_argument("--audio-ckpt", type=Path, default=None, help="Path to Phase 4 best.pt.")
    parser.add_argument("--num-steps", type=int, default=20, help="Flow-matching Euler steps.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--scenes",
        type=str,
        default="0,2,1,5,6,7",
        help="Comma-separated CIFAR-10 class indices to synthesize.",
    )
    args = parser.parse_args(argv)
    scene_classes = [int(tok.strip()) for tok in args.scenes.split(",") if tok.strip()]
    run_scene_to_audio_demo(
        image_ckpt=args.image_ckpt,
        audio_ckpt=args.audio_ckpt,
        scene_classes=scene_classes,
        num_steps=args.num_steps,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
