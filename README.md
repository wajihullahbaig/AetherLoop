# Project AetherLoop: Unified Recurrent-Depth Architectures Across Vision, OCR, Image Generation, and Audio

**AetherLoop** investigates a single unifying architectural paradigm—**weight-tied Prelude–Core–Coda looping with classical signal-processing input injection**—applied sequentially across four modalities on a single GPU in PyTorch.

> For LLM coding instructions, engineering standards, and testing/logging rules, see [`AGENTS.md`](./AGENTS.md). For visual & technical architecture details across every modality, see [`ARCHITECTURE.md`](./ARCHITECTURE.md). For benchmarks, quality audits, and documentation figures, see [`Results.MD`](./Results.MD).

## 1. Executive Summary & Core Thesis

Instead of building deeper, parameter-heavy models per modality, AetherLoop reuses a shared middle block (`Core`) across $T$ recurrent passes inside four distinct tasks:

1. **Computer Vision (Geometry & Feature Refinement — Geometric Dewarping):** Iterative Geometric-Semantic Loop (IGSL) using classical pyramids (Sobel/Hessian/Laplacian) + differentiable warping (`F.grid_sample`). _Task & Objective:_ **Dense 2D warp regression** (not classification or image generation) — given a perspective-skewed or curved image, predict the per-pixel `(dx, dy)` offset field that straightens it back into a canonical rectangle (measured by Endpoint Error / EPE and Mask IoU). This exact dewarping backbone is reused directly in Phase 2.
2. **Optical Character Recognition (Dual-Space OCR):** Coupling Phase 1's pixel-space geometric dewarping loops with bidirectional masked-diffusion text loops for skewed, degraded, and mixed handwritten/printed documents (_Objective:_ straighten text crops + unmask characters bidirectionally, measured by CER/WER).
3. **Color Image Generation (`ImageLoop-DiT`):** Adapting the shared looped core (`Looped-DiT` style) with **flow-matching** and optional classical spatial priors (edges/frequency bands) to generate brand-new crisp, full-color RGB images from Gaussian noise iteratively.
4. **Audio Generation (`AudioLoop-DiT`):** Adapting the same looped core with **flow-matching** and classical time-frequency anchors (STFT / Mel-spectrograms / harmonic-percussive separation) for parameter-efficient iterative audio spectrogram synthesis.

### Why This Architecture Is Unique

- **Parameter Efficiency:** Reusing a shared middle block (`Core`) across $T$ recurrent passes achieves the effective depth and constraint-resolution capability of much larger networks on modest single-GPU VRAM.
- **Classical Anchoring (Input Injection):** Re-injecting fixed, handcrafted signal-processing priors (spatial gradients/color pyramids for vision, OCR, and image generation; time-frequency envelopes for audio) at every loop step prevents latent drift and preserves high-frequency geometry/acoustics.
- **Unified Stabilization:**
  1. **Deep Supervision:** Computing auxiliary task loss at _every_ loop depth $t \in \{1, \dots, T\}$ during training (zero inference overhead).
  2. **Self-Modulating / Gated Residual Updates:** Preventing state amplification or collapse across variable loop depths.

---

## 2. Open-Source Datasets & Sources (≤ 1 GB per Problem)

All training data is open-source, lightweight, and capped at **≤ 1 GB per problem** so everything downloads quickly and runs comfortably on a single GPU. Datasets are stored under `data/<modality>/` (git-ignored).

| Phase / Modality                               | Primary Dataset (Open Source)                                                                            | Approx. Size      | Source / Download Link                                                                                                                                                                              | Notes                                                  |
| :--------------------------------------------- | :------------------------------------------------------------------------------------------------------- | :---------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------- |
| **Phase 1: Vision (IGSL)**                     | Synthetic Warped Shapes & Grids (generated locally via `src/data/`) + optional **MNIST / Fashion-MNIST** | ~15–60 MB         | `torchvision.datasets` / local procedural generator                                                                                                                                                 | Exact ground-truth homography & TPS deformation fields |
| **Phase 2: OCR (Dual-Space)**                  | **IIIT5K-Words** + **IAM / EMNIST** subset (or synthetic warped document crops)                          | ~100–300 MB       | [IIIT5K](https://cvit.iiit.ac.in/research/projects/cvit-projects/the-iiit-5k-word-dataset) · [EMNIST via torchvision](https://pytorch.org/vision/stable/generated/torchvision.datasets.EMNIST.html) | Paired with synthetic skew/noise augmentation          |
| **Phase 3: Color Image Gen (`ImageLoop-DiT`)** | **CIFAR-10** (32×32 RGB) and **Oxford-102 Flowers** (resized to 64×64 or 128×128 RGB)                    | ~170 MB / ~330 MB | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [Oxford-102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) (`torchvision.datasets`)                                         | Fast full-color RGB iteration on a single GPU          |
| **Phase 4: Audio Gen (`AudioLoop-DiT`)**       | **ESC-50** (environmental sounds) or **Speech Commands v0.02** (subset)                                  | ~600 MB           | [ESC-50 (GitHub)](https://github.com/karolpiczak/ESC-50) · [torchaudio SpeechCommands](https://pytorch.org/audio/stable/generated/torchaudio.datasets.SPEECHCOMMANDS.html)                          | Clean short clips for Mel-spectrogram flow matching    |

> **Rule:** Never exceed 1 GB of raw disk space for any single phase without updating the dataset table above. Download scripts should live under `scripts/download_data.py` and verify checksums/sizes.

---

## 3. Output Folder Structure & Tracking

Every training or evaluation run automatically records all artifacts in a timestamped, self-contained directory so experiments are easy to compare and audit:

```text
outputs/
└── <phase_name>/                      # e.g., phase1_vision_igsl, phase3_image_loop_dit
    └── <run_name>_<YYYYMMDD_HHMMSS>/
        ├── config.yaml                # Exact snapshot of hyperparameters used
        ├── train.log                  # Formatted console + file log (loss, LR, ETA)
        ├── metrics.csv                # Tabular step/epoch metrics
        ├── metrics.jsonl              # Machine-readable per-step logs
        ├── checkpoints/
        │   ├── best.pt                # Best validation checkpoint
        │   └── last.pt                # Most recent checkpoint
        └── plots/                     # High-DPI JPG plots (headless matplotlib)
            ├── loss_curves.jpg        # Total train vs. val loss (raw + smoothed EMA)
            ├── per_loop_loss.jpg      # Overlay of L_{t=1} .. L_{t=T}
            ├── metrics_overview.jpg   # Task KPIs, LR, grad norm, VRAM, throughput
            └── samples/
                └── epoch_XXX.jpg      # Warps, OCR unmasking, RGB grids, or spectrograms
```

---

## 4. Repository Structure

```text
aetherloop/
├── configs/                    # YAML configs per phase & experiment
│   ├── base.yaml
│   ├── phase1_vision_igsl.yaml
│   ├── phase2_ocr_dual.yaml
│   ├── phase3_image_loop_dit.yaml
│   └── phase4_audio_loop.yaml
├── data/                       # Git-ignored open-source datasets (≤ 1 GB each)
├── src/
│   ├── core/                   # Shared modality-agnostic loop engine
│   │   ├── __init__.py
│   │   ├── looped_block.py     # Weight-tied Prelude-Core-Coda wrapper
│   │   ├── deep_supervision.py # Multi-depth auxiliary loss aggregator
│   │   └── halting.py          # Optional dynamic early-exit / entropy gate
│   ├── priors/                 # Classical signal-processing anchors (fixed/frozen)
│   │   ├── __init__.py
│   │   ├── vision_priors.py    # Gaussian/Laplacian pyramid, Sobel, Hessian
│   │   └── audio_priors.py     # STFT, Mel filterbanks, HPSS envelopes
│   ├── models/                 # Modality-specific assemblies
│   │   ├── __init__.py
│   │   ├── vision_igsl.py      # Phase 1: IGSL + differentiable grid_sample warp
│   │   ├── ocr_dual_loop.py    # Phase 2: Geometric warp + Masked Diffusion decoder
│   │   ├── image_loop_dit.py   # Phase 3: Looped flow-matching for color RGB images
│   │   └── audio_loop_dit.py   # Phase 4: Looped flow-matching on spectrograms
│   ├── data/                   # Dataset loaders & synthetic corruptors
│   └── utils/                  # Seed, AMP, checkpointing, logging & plotting
│       ├── __init__.py
│       ├── logger.py           # Console/file logger + CSV/JSONL metric writer
│       ├── plotter.py          # Headless matplotlib -> JPG curve/dashboard saver
│       └── visualizer.py       # Per-loop warps, OCR unmasking, RGB grids, spectrograms
├── tests/                      # pytest unit tests per module
├── scripts/                    # Clean CLI entry points
│   ├── download_data.py        # Fetches open-source datasets (enforces ≤ 1 GB cap)
│   ├── train.py
│   ├── eval.py
│   └── visualize_loops.py      # Renders per-loop warps, unmasking, RGB, or spectrograms
├── outputs/                    # Git-ignored run artifacts (logs, csv, checkpoints, JPG plots)
├── pyproject.toml
├── AGENTS.md                   # Engineering standards & LLM collaboration rules
└── README.md
```

---

## 5. Phased Implementation Roadmap (One Item at a Time)

### Phase 0: Core Engine, Logging/Plotting & Data Tooling

- [x] ~~**0.1:** Initialize project (`pyproject.toml`, seeding, YAML config loader, run directory creator).~~
- [x] ~~**0.2:** Implement `src/utils/logger.py` and `src/utils/plotter.py` — structured console/file/CSV/JSONL logging + headless `matplotlib` generator exporting JPG plots.~~
- [x] ~~**0.3:** Implement `src/core/looped_block.py` — weight-tied `Prelude -> Core (x T) -> Coda` container supporting input injection and returning intermediate states $[h_1, \dots, h_T]$.~~
- [x] ~~**0.4:** Implement `src/core/deep_supervision.py` — weighted loss wrapper over all intermediate loop outputs returning total loss + per-loop loss dict.~~
- [x] ~~**0.5:** Write `tests/test_looped_block.py` and `tests/test_logger_plotter.py`.~~
- [x] ~~**0.6:** Implement `scripts/download_data.py` to fetch Phase 1–4 open-source datasets cleanly under `data/` (enforcing ≤ 1 GB per dataset).~~

### Phase 1: Computer Vision — Iterative Geometric-Semantic Loop (IGSL)

- [x] ~~**1.1:** Implement `src/priors/vision_priors.py` (Laplacian pyramid + Sobel/Hessian edge maps).~~
- [x] ~~**1.2:** Implement `src/models/vision_igsl.py` with a differentiable warp head (`F.grid_sample`).~~
- [x] ~~**1.3:** Build synthetic warped geometric dataset generator (exact ground-truth deformation fields).~~
- [x] ~~**1.4:** Train & benchmark `T=1` vs. `T=4` on accuracy, VRAM, and latency with JPG plots.~~
- [x] ~~**1.5:** Export per-loop JPG strips showing progressive grid straightening across $t=1 \dots 4$.~~

### Phase 2: OCR — Dual-Space Looped OCR

- [x] ~~**2.1:** Add skewed/noisy document-crop loader (EMNIST + synthetic warps; IIIT5K downloader registered).~~
- [x] ~~**2.2:** Implement `src/models/ocr_dual_loop.py` (pixel-space IGSL + token-space bidirectional masked diffusion).~~
- [x] ~~**2.3:** Benchmark CER/WER against a standard autoregressive baseline with JPG curves.~~
- [x] ~~**2.4:** Export JPG visualizations of loop-by-loop unmasking + warp alignment.~~

### Phase 3: Color Image Generation — Looped Flow-Matching (`ImageLoop-DiT`)

- [x] ~~**3.1:** Build RGB data pipeline (`CIFAR-10` / `Oxford-102 Flowers`) with optional classical edge/frequency anchors.~~
- [x] ~~**3.2:** Implement `src/models/image_loop_dit.py` with Deep Supervision across loop depths.~~
- [x] ~~**3.3:** Train & periodically export color RGB sample grids and per-loop progression strips (`plots/samples/epoch_XXX.jpg`).~~
- [x] ~~**3.4:** Benchmark **loop depth inside each step** vs. **total denoising steps** at matched inference FLOPs.~~

### Phase 4: Audio Generation — Looped Flow-Matching (`AudioLoop-DiT`)

- [x] ~~**4.1:** Implement `src/priors/audio_priors.py` (Mel-spectrogram, STFT phase/magnitude, optional HPSS).~~
- [x] ~~**4.2:** Implement `src/models/audio_loop_dit.py` reusing the Phase 3 looped flow-matching engine.~~
- [x] ~~**4.3:** Train on synthetic tonal/percussive spectrograms with periodic JPG snapshots~~ _(ESC-50 real-data loader ready via `--audio-source esc50` / `dataset.source=esc50`)_
- [x] ~~**4.4:** Benchmark **loop depth inside each step** vs. **total denoising steps** at matched inference FLOPs.~~

### Phase 5: Cross-Modal Synthesis

- [x] ~~**5.1:** Compare weight-sharing statistics, optimal loop counts $T^*$, and halting entropy across all four modalities via side-by-side JPG summary plots.~~
- [x] ~~**5.2:** Optional Capstone Demo: _Visual-Scene-to-Audio_ pipeline (Phase 3 $\to$ Sobel edge bridge $\to$ Phase 4) via `scripts/demo_scene_to_audio.py`.~~

### Phase 6: Real Data Multi-Modality Test

- [x] ~~**_6.1:_** Single Unified Architecture (`UnifiedAetherLoop`) for all modalities on a single GPU (`src/models/unified_aetherloop.py`, `configs/phase6_unified_aetherloop.yaml`, `configs/phase6_unified_hq.yaml`), running on real CIFAR-10 + real TinyShakespeare + Audio Mel/HPSS (with `--audio-source esc50` support).~~
- [x] ~~**_6.2:_** Generate text, audio, images, and classify from the single shared core (`scripts/train_unified.py`).~~
- [x] ~~**6.3:** Publish benchmarks, results, and documentation figures in [`Results.MD`](./Results.MD) and [`docs/figures/`](./docs/figures/).~~

### Phase 7 (Optional / Later): Audio Vocoder & Waveform Playback

- [ ] **7.1:** Add an optional vocoder (e.g., Griffin-Lim baseline or lightweight HiFi-GAN) to convert generated Phase 4 / Phase 6 log-Mel spectrograms into playable `.wav` audio so generated audio can be heard and audited qualitatively.

### Phase 7 (Optional / Later): Audio Vocoder & Waveform Playback

- [ ] **7.1:** Add an optional vocoder (e.g., Griffin-Lim baseline or lightweight HiFi-GAN) to convert generated Phase 4 / Phase 6 log-Mel spectrograms into playable `.wav` audio so generated audio can be heard and audited qualitatively.
