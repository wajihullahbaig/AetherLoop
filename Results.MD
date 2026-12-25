# Project AetherLoop — Experiment Results & Benchmarks

This document records all completed single-GPU experiments (`Quadro RTX 5000 with Max-Q Design`, `PyTorch 2.5.1`, `bfloat16` AMP) across Phases 1–6 of **Project AetherLoop**, alongside clean documentation figures stored under [`docs/figures/`](./docs/figures/).

> **Note:** Raw run directories (`outputs/`) and downloaded datasets (`data/`) are git-ignored. Reproducible figures for documentation live in `docs/figures/` and can be regenerated via `python scripts/generate_doc_figures.py`.

---

## Architecture Overview

![Project AetherLoop Unified Recurrent-Depth Architecture](./docs/figures/architecture_overview.jpg)

A single weight-tied `LoopedBlock` (`InputInjector -> Shared Core -> GatedResidualUpdate`) is reused across $T$ recurrent passes with frozen classical signal-processing anchors (Sobel/Hessian/Laplacian pyramids for Vision; Harmonic-Percussive Source Separation for Audio) and Deep Supervision across all loop depths $t \in \{1, \dots, T\}$.

---

## Current Results Summary (Phases 1–4)

![Phases 1-4 Quantitative Benchmarks](./docs/figures/phase1_to_4_benchmarks.jpg)

### Phase 1: Vision — Iterative Geometric-Semantic Loop (`VisionIGSL`)

Dense 2D warp regression `(dx, dy)` using classical pyramids + differentiable `F.grid_sample` iterative re-warping (`bfloat16`, fixed seed `42`).

| Run / Dataset | Loops ($T$) | Params | Val EPE $\downarrow$ | Val IoU $\uparrow$ | Peak VRAM | Latency / Batch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic Shapes (baseline config) | 1 | 152,802 | 0.1092 | 0.4516 | 527.4 MB | 89.76 ms |
| Synthetic Shapes (baseline config) | 4 | 152,802 | 0.1090 | 0.4505 | 1,818.9 MB | 660.20 ms |
| Synthetic Shapes (tuned dilation=4) | 1 | 162,530 | 0.0584 | 0.8185 | 541.9 MB | 74.10 ms |
| Synthetic Shapes (tuned dilation=4) | **4** | **162,530** | **0.0482** | **0.8344** | 1,833.3 MB | 750.57 ms |
| **CIFAR-10 (warped RGB, real)** | 1 | 162,530 | 0.0505 | **0.9923** | 312.0 MB | 89.07 ms |
| **CIFAR-10 (warped RGB, real)** | **4** | **162,530** | **0.0499** | 0.9902 | 1,037.5 MB | 399.32 ms |

* **Key Takeaway:** Increasing loop depth from $T=1$ to $T=4$ on the tuned synthetic benchmark cuts validation EPE by **17.5%** (`0.0584 -> 0.0482`) and boosts IoU (`0.8185 -> 0.8344`) with **zero extra parameters**, trading $\sim 3.4\times$ VRAM and compute for effective depth. Monotonic per-loop validation refinement: `t1=0.0652 -> t2=0.0531 -> t3=0.0492 -> t4=0.0482`.

---

### Phase 2: Dual-Space Looped OCR (`DualSpaceLoopedOCR` vs. AR Baseline)

Pixel-space `VisionIGSL` dewarping ($T_{\text{vis}}=3$) coupled with a token-space bidirectional masked-diffusion decoder ($T_{\text{txt}}=4$), benchmarked against a single-pass causal autoregressive baseline (15 epochs, synthetic warped document crops).

| Model | Params | Best Val CER $\downarrow$ | Final Val CER $\downarrow$ | Final Val WER $\downarrow$ | Val EPE $\downarrow$ | Peak VRAM | Latency / Batch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Autoregressive Baseline | 1,954,441 | 0.8445 | 1.0169 | 1.2817 | — | 128.0 MB | 118.64 ms |
| **Dual-Space Looped OCR** | **1,600,948** | **0.7890** | **0.7964** | **1.0000** | **0.0661** | 1,170.7 MB | 447.83 ms |

* **Key Takeaway:** With **18.1% fewer parameters**, `DualSpaceLoopedOCR` outperformed the autoregressive baseline on both final CER (`0.7964` vs. `1.0169`) and final WER (`1.0000` vs. `1.2817`) while simultaneously dewarping skewed inputs (`val_epe=0.0661`). Per-loop train text loss dropped monotonically (`t1=1.7417 -> t2=1.6097 -> t3=1.5830 -> t4=1.5820`).

---

### Phase 3: Color Image Generation (`ImageLoopDiT` on Real CIFAR-10)

Weight-tied AdaLN-DiT ($T=4$, `2,625,329` params) trained with Flow-Matching on **real CIFAR-10** ($32\times32$ RGB, 25,000 train / 1,024 val, 15 epochs, `bfloat16`).

* **Final Validation:** `val_loss=0.2067` | `proxy_fid=0.5302` | `color_mean_l1=0.0230` | `peak_vram=1,145.2 MB`
* **Per-Loop Refinement (Final Val):** `t1=0.2125 -> t2=0.2060 -> t3=0.2053 -> t4=0.2053`

**Matched-FLOPs Benchmark ($S \times T = 40$ core passes):**

| Configuration | Proxy FID $\downarrow$ | Color Mean L1 $\downarrow$ | Color Std L1 $\downarrow$ | Latency / Batch |
| :--- | :---: | :---: | :---: | :---: |
| `S=40, T=1` | **0.12** | 0.0081 | **0.0150** | 1,175.7 ms |
| `S=20, T=2` | **0.12** | 0.0088 | 0.0219 | 1,164.9 ms |
| `S=10, T=4` | 0.17 | **0.0057** | 0.0485 | **1,077.4 ms** |

---

### Phase 4: Audio Spectrogram Generation (`AudioLoopDiT` + HPSS)

Reuses the Phase 3 `ImageLoopDiT` engine ($T=4$, `2,616,849` params) on $64\times64$ log-Mel spectrograms anchored by frozen classical Harmonic-Percussive Source Separation (`HPSSPrior`).

* **Best Validation:** `val_loss=0.1988` (epoch 13) | Final `val_loss=0.2125` | `spectral_convergence=0.2073` | `mel_l1=0.1370` | `proxy_fad=0.3280` | `peak_vram=2,615.0 MB`
* **Per-Loop Refinement (Final Val):** `t1=0.2573 -> t2=0.2039 -> t3=0.2024 -> t4=0.2032` (**21.0% error drop** from $t=1$ to $t=4$!)

**Matched-FLOPs Benchmark ($S \times T = 40$ core passes):**

| Configuration | Proxy FAD $\downarrow$ | Mean Mel L1 $\downarrow$ | Latency / Batch |
| :--- | :---: | :---: | :---: |
| `S=40, T=1` | 0.42 | 0.0059 | 1,812.1 ms |
| `S=20, T=2` | 0.28 | 0.0030 | 1,577.7 ms |
| **`S=10, T=4`** | **0.25** | **0.0021** | **1,465.6 ms** |

* **Key Takeaway:** On structured time-frequency spectrograms with HPSS anchoring, allocating compute to **internal loop depth** (`S=10, T=4`) beat pure ODE step depth (`S=40, T=1`) by **40.5% on proxy FAD** (`0.25` vs `0.42`), **64.4% on Mel L1** (`0.0021` vs `0.0059`), and ran **19.1% faster**.

---

## Phase 5: Cross-Modal Synthesis & Capstone Demo

### 5.1 Cross-Modal Loop Synthesis

![Phase 5.1 Cross-Modal Summary](./docs/figures/cross_modal_summary.jpg)

### 5.2 Visual-Scene-to-Audio Capstone (`scripts/demo_scene_to_audio.py`)

Chains the trained Phase 3 `ImageLoopDiT` (CIFAR-10 RGB scenes) $\to$ frozen `SobelFilter` edge-energy bridge (modulating acoustic CFG smoothly across `[1.5, 2.8]`) $\to$ Phase 4 `AudioLoopDiT` (HPSS-anchored log-Mel spectrograms).

| Metric | Value |
| :--- | :---: |
| Scenes Synthesized | 6 (`airplane`, `bird`, `car`, `dog`, `frog`, `horse`) |
| Mean Scene Luminance | `0.4972` |
| Mean Sobel Edge Energy | `0.0621` |
| Generated Audio Spec Std | `0.1980` |
| Image Gen Latency (6 × 20 steps) | `805.3 ms` |
| Audio Gen Latency (6 × 20 steps) | `3,910.3 ms` |
| Total Pipeline Latency | `4,715.6 ms` |
| Peak GPU VRAM | **41.5 MB** |

![Phase 5.2 Visual-Scene-to-Audio Storyboard](./docs/figures/scene_to_audio_storyboard.jpg)

![Phase 5.2 AudioLoop-DiT Per-Loop Refinement](./docs/figures/audio_loop_refinement.jpg)

---

## Phase 6: Single Unified Multi-Modal Architecture (`UnifiedAetherLoop`)

A single weight-tied `LoopedBlock` (`UnifiedLoopedCore`, `T=4`) shared across **all four tasks simultaneously** on one GPU (`configs/phase6_unified_aetherloop.yaml`, `scripts/train_unified.py`):

* **Parameter Breakdown:**
  * Shared `LoopedBlock` (`core` + `injector` + `updater`): **2,498,305 params (91.8%)**
  * Modality-specific Preludes & Codas (all 4 tasks combined): **222,091 params (8.2%)**
  * **Total:** **2,720,396 params** (vs. ~8.8M across separate per-modality models)
* **Training Setup:** 8 epochs × 80 round-robin steps (640 total steps, 160 steps per task), `batch_size=32`, `bfloat16`, peak VRAM **1,733.2 MB**, wall-clock **2m 05s**.

| Task | Dataset | Epoch 1 Val | Epoch 8 Val | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `image_cls` | **CIFAR-10 (real)** | Acc `15.82%` / Loss `2.2924` | **Acc `32.03%` / Loss `1.9046`** | +16.2 pts in 160 cls steps |
| `image_gen` | **CIFAR-10 (real)** | Loss `0.7380` / Color L1 `0.0469` | **Loss `0.3629` / Color L1 `0.0061`** | 50.8% flow-loss drop |
| `audio_gen` | Synthetic Mel + HPSS | Loss `0.3977` / SC `0.2712` / L1 `0.1907` | **Loss `0.1174` / SC `0.1511` / L1 `0.1004`** | 70.5% flow-loss drop |
| `text_gen` | **TinyShakespeare (real, 1.1 MB)** | Loss `2.6836` / BPC `3.8716` | **Loss `2.5883` / BPC `3.7341`** | Learned speaker-line structure |
| **Combined** | **4-task mean val loss** | `1.5279` | **`1.2433`** | Monotonic improvement every epoch |

![Phase 6 Unified AetherLoop Multi-Modal Outputs](./docs/figures/unified_aetherloop_samples.jpg)

![Phase 6 Unified Training Curves](./docs/figures/unified_training_curves.jpg)

![Phase 6 Unified Metrics Overview](./docs/figures/unified_metrics_overview.jpg)

---

## Real Dataset Results

This section tracks full **real-world open-source dataset** runs (each strictly ≤ 1 GB under `data/`). Completed runs are filled in; pending datasets have reserved slots ready to populate as they are downloaded and trained to full convergence.

| Phase / Task | Real Open-Source Dataset | Disk Size | Status | Primary Metrics | Run Command |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Phase 1: Vision IGSL** | CIFAR-10 (warped RGB) | ~170 MB | **Completed** | $T=4$: EPE `0.0499`, IoU `0.9902` ($T=1$: EPE `0.0505`, IoU `0.9923`) | `python scripts/train.py --config configs/phase1_vision_igsl.yaml` |
| **Phase 1: Vision IGSL** | Fashion-MNIST (warped) | ~35 MB | Downloaded / Pending run | *TBD* | `python scripts/download_data.py --dataset fashion_mnist` |
| **Phase 2: Dual-Space OCR** | EMNIST Balanced | ~560 MB | Pending download & run | *TBD (CER / WER / EPE)* | `python scripts/download_data.py --dataset emnist` |
| **Phase 2: Dual-Space OCR** | IIIT5K-Words | ~100 MB | Pending download & run | *TBD (CER / WER)* | `python scripts/download_data.py --dataset iiit5k` |
| **Phase 3: ImageLoop-DiT** | CIFAR-10 (32×32 RGB) | ~170 MB | **Completed** | Val Loss `0.2067`, Proxy FID `0.5302`, Color L1 `0.0230`; `S=20,T=2` FID `0.12` | `python scripts/train_image_gen.py --config configs/phase3_image_loop_dit.yaml --benchmark-flops` |
| **Phase 3: ImageLoop-DiT** | Oxford-102 Flowers | ~340 MB | Pending download & run | *TBD (Proxy FID / Color L1 / SSIM)* | `python scripts/download_data.py --dataset flowers102` |
| **Phase 4: AudioLoop-DiT** | ESC-50 (2,000 × 5s WAV) | ~600 MB | Pending download & run | *TBD (Spectral Conv / Mel L1 / Proxy FAD)* | `python scripts/download_data.py --dataset esc50` |
| **Phase 6: Unified (Image)** | CIFAR-10 (real) | ~170 MB | **Smoke Run Done** | Cls Acc `32.03%`, Gen Loss `0.3629`, Color L1 `0.0061` (8 ep / 160 steps/task) | `python scripts/train_unified.py --config configs/phase6_unified_aetherloop.yaml` |
| **Phase 6: Unified (Text)** | TinyShakespeare (real) | ~1.1 MB | **Smoke Run Done** | Val Loss `2.5883`, BPC `3.7341` (8 ep / 160 steps/task) | `python scripts/download_data.py --dataset tiny_shakespeare` |
| **Phase 6: Unified (Audio)** | ESC-50 (real) | ~600 MB | Pending download & run | *TBD (full unified real-data run)* | `python scripts/train_unified.py --config configs/phase6_unified_aetherloop.yaml --audio-source esc50` |

### Next Steps for Full Real-Dataset Scaling
1. Download `esc50` (`python scripts/download_data.py --dataset esc50`) and `emnist` (`python scripts/download_data.py --dataset emnist`).
2. Run an extended Phase 6 unified schedule (e.g., `--epochs 30 --steps-per-epoch 256 --audio-source esc50`) to replace the 8-epoch smoke-run numbers above with fully converged real-data metrics across all modalities.
3. Update the table above with final converged metrics and regenerate documentation figures via `python scripts/generate_doc_figures.py`.
