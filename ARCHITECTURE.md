# Project AetherLoop — Architecture Guide

This document explains **how Project AetherLoop is designed and assembled** — the shared recurrent-depth engine, the classical signal-processing anchors, the exact neural network blocks, tensor shapes, parameter counts, and how each modality (Vision, OCR, Image Generation, Audio Generation, Cross-Modal Capstone, and the Unified Multi-Modal model) fits together.

For quantitative results and visual audits, see [`Results.MD`](./Results.MD). For engineering and testing rules, see [`AGENTS.md`](./AGENTS.md).

---

## 1. Unified Core Design Philosophy

Instead of stacking dozens of distinct layers for each modality, AetherLoop reuses a **single weight-tied `Core`** inside a `Prelude -> Core (× T) -> Coda` container ([`src/core/looped_block.py`](./src/core/looped_block.py)):

![Project AetherLoop Unified Recurrent-Depth Architecture](./docs/figures/architecture_overview.jpg)

```mermaid
flowchart LR
    X["Modality Input x"] --> P["Prelude (lightweight adapter)"]
    P --> H0["Initial Latent h_0"]
    A["Classical Anchor / Prior\n(Sobel, Hessian, Laplacian, HPSS)"] --> INJ
    H0 --> INJ["InputInjector\n(add / concat / gated_add)"]
    Hprev["State h_{t-1}"] --> INJ
    INJ --> C["Weight-Tied Core\n(reused T times)"]
    C --> D["Candidate Delta Δ_t"]
    Hprev --> G["GatedResidualUpdate\nh_t = h_{t-1} + σ(g) · Δ_t"]
    D --> G
    G -->|"repeat t = 1..T"| Hprev
    G -->|"each step (train)"| DS["Coda -> DeepSupervisionLoss\nL = Σ w_t · L_t"]
    G -->|"final step T (infer)"| OUT["Coda -> Task Output"]
```

### Shared Core Modules (`src/core/`)

| Module | File | Role & Exact Formula / Behavior |
| :--- | :--- | :--- |
| **`InputInjector`** | `src/core/looped_block.py` | Re-injects fixed classical priors or prelude anchor `a` into `h_{t-1}` at **every loop step** to prevent latent drift. Modes: `none`, `add` (`h + s·Pa`), `concat` (`P[h; a]`), `gated_add` (`h + σ(W[h; Pa])·Pa`). Works on both `[B, N, D]` (`channel_dim=-1`) and `[B, C, H, W]` (`channel_dim=1`). |
| **`GatedResidualUpdate`** | `src/core/looped_block.py` | Stabilizes deep recurrence by computing bounded element-wise gate `g = σ(W[h_{t-1}; Δ_t])`: `residual` (`h_{t-1} + g ⊙ Δ_t`) or `convex` (`(1 - g) ⊙ h_{t-1} + g ⊙ Δ_t`). Zero-weight init with negative/zero bias ensures gentle updates from step 1. |
| **`LoopedBlock` (v2)** | `src/core/looped_block.py` | Orchestrates `Prelude -> [Injector -> Core -> GatedResidualUpdate] × T -> Coda`, optional dynamic `anchor_fn(h_{t-1}, t)`, `torch.utils.checkpoint` gradient checkpointing, **Truncated BPTT (`bptt_steps=k`)** with `torch.clear_autocast_cache()` at `grad_start_step` (preventing detached FP16 AMP weight reuse inside `no_grad` prefixes!), and **randomized training depth (`train_loop_range=(lo, hi)`)** for test-time extrapolation. |
| **`MultiModalConvNeXtCore` & `GRN`** | `src/core/convnext_core.py` | Weight-tied ConvNeXt V2 core (`arXiv:2612.37755`) with `7×7` depthwise 2D conv (images/latents/Mel) + optional left-padded causal 1D DW-conv (text), **`float32`-safe `GRN`** (Global Response Normalization with strict causal cumulative mode), AdaLN conditioning, and `loop_step_embed`. |
| **`PerLoopLoRALinear`** | `src/core/lora.py` | Native PyTorch loop-indexed low-rank adapter (`B_t @ A_t`, zero-init `B_t`, zero `peft` dependency) enabling identity-preserving loop retrofitting of pretrained Transformers. |
| **`DeepSupervisionLoss`** | `src/core/deep_supervision.py` | Aggregates task loss across all intermediate loop outputs `[y_1, ..., y_T]`: `L_total = Σ_{t=1}^T w_t · L(y_t, target)`. Default `exponential` schedule (`w_t = decay^{T-t}`, normalized so sum = 1) weights deeper steps higher with **zero inference overhead**. |
| **`EntropyHaltingGate` & Diagnostics** | `src/core/halting.py` | Computes relative state convergence `||h_t - h_{t-1}||_2 / (||h_{t-1}||_2 + ε)`, normalized Shannon entropy, optimal loop depth `T*`, and optional ACT halting probability head. |

**Memory vs. Compute Trade-off:** Weight-tying keeps **parameter count constant** regardless of loop count $T$, while scaling effective depth linearly as $O(T)$. Compute and un-checkpointed activation VRAM scale as $O(T)$ (mitigated by `bfloat16`/`float16` AMP and optional `gradient_checkpointing=True`).

---

## 2. Classical Signal-Processing Anchors (`src/priors/`)

All priors are **frozen (zero trainable parameters)** and implemented in pure differentiable PyTorch buffers so gradients flow straight back through warping operations:

* **Vision Priors (`src/priors/vision_priors.py`):**
  * **`SobelFilter`**: Fixed 3×3 `kx, ky` filters on Rec. 601 luminance → `[gx, gy, grad_mag]` (`[B, 3, H, W]`).
  * **`HessianFilter`**: Light 3×3 binomial smoothing followed by 2nd-order derivatives `[I_xx, I_yy, I_xy]` → `[trace, det]` (`[B, 2, H, W]`, or 5 channels with raw components). Captures curvature, blobs, and corners.
  * **`Gaussian/Laplacian Pyramid`**: Multi-scale bandpass residuals (`num_pyramid_levels=3`) preserving coarse-to-fine edge structure.
* **Audio Priors (`src/priors/audio_priors.py`):**
  * **`STFTTransform` & `MelFilterbank`**: Differentiable STFT magnitude/phase and triangular log-Mel filterbanks.
  * **`HPSSPrior`**: Classical median/average-style Harmonic-Percussive Source Separation along time (horizontal smoothing → harmonic envelope) vs. frequency (vertical smoothing → percussive envelope) → `[B, 2, F, T]`.

---

## 3. Modality-by-Modality Architecture Breakdown

### Phase 1: Vision — Iterative Geometric-Semantic Loop (`VisionIGSL`)

* **File:** [`src/models/vision_igsl.py`](./src/models/vision_igsl.py)
* **Task:** Dense 2D warp regression — predict per-pixel `(dx, dy)` offset field in `[-1, 1]` that straightens perspective-skewed (homography) or curved (TPS) images.
* **Params:** `152K–163K` (standard config, `hidden_channels=64`) · deeper config `hidden_channels=128`.

```mermaid
flowchart LR
    X["Warped Image\n[B, C, H, W]"] --> CAT["Concat CoordConv\n(x, y) -> [B, C+2, H, W]"]
    CAT --> PRE["Prelude Conv2d×2\n+ GroupNorm + GELU"]
    PRE --> H["Latent State h_t\n[B, Hc, H, W]"]
    H -->|"anchor_fn (t>1)"| CODA1["WarpHead -> flow_est\n[B, 2, H, W]"]
    CODA1 --> GS["F.grid_sample (fp32)\nwarped_x"]
    GS --> VP["VisionPriorExtractor\nSobel + Hessian + Laplacian"]
    VP --> ANC["Anchor [P + flow(2) + coords(2)]"]
    ANC --> CORE["MultiScaleConvCore × T\n3×3 local + dilated 3×3 + GAP"]
    H --> CORE
    CORE --> HEAD["WarpHead (tanh bounded)\nflow_t [B, 2, H, W]"]
    HEAD --> OUT["Straightened Image\nwarped_t [B, C, H, W]"]
```

* **Networks & Key Design Choices:**
  * **Prelude:** CoordConv (`[image, x, y]`) → two `3×3 Conv2d` layers with `GroupNorm` + `GELU`.
  * **Core (`MultiScaleConvCore`):** Parallel local `3×3 Conv2d`, dilated `3×3 Conv2d` (`dilation=2` or `4` for wider geometric receptive field), and global context branch (`AdaptiveAvgPool2d(1) -> 1×1 Conv -> GELU -> 1×1 Conv`).
  * **Coda (`WarpHead`):** `GroupNorm -> GELU -> 3×3 Conv -> GELU -> 1×1 Conv -> max_displacement · tanh`.
  * **Dynamic Re-Warping:** At step `t > 1`, `anchor_fn` runs `WarpHead` on `h_{t-1}`, warps the input via **`F.grid_sample` in `float32`** (preventing `bfloat16` coordinate quantization), recomputes frozen Sobel/Hessian/Laplacian priors on the *partially straightened* image, and feeds them back into the shared core.
  * **Loss:** Deep-supervised weighted combination of flow L1/Smooth-L1 loss (EPE) + warped image reconstruction loss.

---

### Phase 2: OCR — Dual-Space Looped OCR (`DualSpaceLoopedOCR`)

* **File:** [`src/models/ocr_dual_loop.py`](./src/models/ocr_dual_loop.py)
* **Task:** Read skewed, curved, blurred, and noisy text crops by coupling **two** `LoopedBlock` engines — pixel-space dewarping + token-space bidirectional masked diffusion.
* **Params:** `1.60M` (vs. `1.95M` for `AutoregressiveOCRBaseline` — **18.1% smaller**).

```mermaid
flowchart LR
    IMG["Skewed Text Crop\n[B, 3, 32, 128]"] --> IGSL["Space 1: VisionIGSL\n(T_vis=3 loops)"]
    IGSL --> STRAIGHT["Straightened Crop\n[B, 3, 32, 128]"]
    STRAIGHT --> VENC["VisualSequenceEncoder\nCNN (stride 8H×4W)"]
    VENC --> MEM["Visual Tokens\n[B, N_vis, D]"]
    TOK["Masked Tokens\n[B, L]"] --> TPRE["TokenPrelude\nEmbed + Pos"]
    TPRE --> TLOOP["Space 2: CrossAttnTransformerCore\n(bidirectional, T_txt=4 loops)"]
    MEM -->|"Cross-Attention"| TLOOP
    TLOOP --> TCODA["LayerNorm + Linear\nLogits [B, L, V]"]
    TCODA -->|"Iterative unmasking"| TEXT["Decoded Text"]
```

* **Networks & Key Design Choices:**
  * **Space 1:** Directly reuses Phase 1 `VisionIGSL` (`vision_hidden_channels=48`, `vision_num_loops=3`).
  * **Visual Encoder (`VisualSequenceEncoder`):** 4-stage CNN (`stride 2, 2, (2,1), (2,1)`) preserving horizontal width (`32` columns) so adjacent characters stay separable.
  * **Space 2 (`CrossAttnTransformerCore`):** Weight-tied **bidirectional** Transformer block (`Pre-LN -> Self-Attention -> Cross-Attention to visual tokens -> GELU FFN`).
  * **Decoding (`decode_iterative`):** Starts from all `<mask>` tokens and iteratively unmasks the highest-confidence anchor characters first across `unmask_steps`, allowing left-and-right context to resolve smudged characters.
  * **Baseline Comparison (`AutoregressiveOCRBaseline`):** Same `VisualSequenceEncoder` + 2 causal left-to-right Transformer layers (no pixel-space IGSL loop) for fair CER/WER benchmarking.

---

### Phase 3: Color Image Generation (`ImageLoopDiT`)

* **File:** [`src/models/image_loop_dit.py`](./src/models/image_loop_dit.py)
* **Task:** Class-conditional full-color RGB generation from Gaussian noise via **Rectified Flow / Flow-Matching** (`x_t = (1-t)x_0 + t·x_1`, target velocity `v* = x_1 - x_0`).
* **Params:** `2.63M` (standard `d_model=256`, `patch_size=4`, `T=4`) · `~14M` (deep config `d_model=512`, `core_depth=3`, `patch_size=2`, `T=4`).

```mermaid
flowchart LR
    XT["Noisy RGB x_t\n[B, 3, H, W]"] --> PE["PatchEmbedPrelude\nConv2d(p, p) + 2D Sincos Pos"]
    TVAL["Time t ∈ [0,1]"] --> TE["TimestepEmbedder\n(sinusoidal + MLP)"]
    Y["Class Label y\n(+null CFG slot)"] --> LE["LabelEmbedder"]
    TE --> COND["cond = t_emb + y_emb\n[B, D]"]
    LE --> COND
    PE --> CORE["LoopedDiTCore × T\n(core_depth × AdaLNDiTBlock)"]
    COND -->|"shift/scale/gate"| CORE
    CORE --> CODA["UnpatchifyCoda\nLayerNorm + Linear -> Reshape"]
    CODA --> V["Velocity Field v_t\n[B, 3, H, W]"]
    V --> ODE["Euler / Heun ODE\n+ CFG (cfg_scale)"]
```

* **Networks & Key Design Choices:**
  * **Prelude (`PatchEmbedPrelude`):** Non-overlapping `Conv2d(kernel=p, stride=p)` + fixed 2D sinusoidal positional embeddings.
  * **Core (`LoopedDiTCore`):** Stack of `core_depth` **AdaLN-Zero** Transformer blocks (`adaLN -> 6 chunks: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`, zero-initialized for stable recurrence).
  * **Coda (`UnpatchifyCoda`):** Maps `[B, N, D]` patch tokens back to `[B, 3, H, W]` velocity field.
  * **Inference:** Integrates from `t=0` (Gaussian noise) to `t=1` (RGB image) with **Classifier-Free Guidance (CFG)** (`v = v_uncond + s·(v_cond - v_uncond)`). Also supports `sample_with_loop_progression()` to visualize internal loop refinement `k=1..T` within a single denoising step.

#### Phase 3B Revision: `LoopedUNet-FM` + Time-Gated Multi-Scale Priors

* **File:** [`src/models/looped_unet_fm.py`](./src/models/looped_unet_fm.py) · **Config:** [`configs/phase3_looped_unet_cifar10.yaml`](./configs/phase3_looped_unet_cifar10.yaml)
* **Why:** Replaces the flat `patch_size=4` (8×8) bottleneck on raw 32×32 RGB pixels with full-resolution `32→16→8→16→32` skip connections, learnable loop-step embeddings (`pass_step_index=True`), and a **9-channel frozen `TimeGatedMultiScalePrior`** (CoordConv `(x, y, r)`, Gaussian low-pass RGB, DoG silhouette, Sobel edge magnitude, and Laplacian detail — gated per band by `sigmoid(MLP(cond))` so noisy early steps ignore noise edges and late steps `t→1` sharpen contours).
* **Params:** `5.94M` total (`3.02M` shared bottleneck core). Matches `ImageLoop-DiT` Deep param-for-param while cutting wall-clock time by **47%** and eliminating patch seams completely. *(Diagnostic caveat: full-resolution skips bypassed the `8×8` loop, giving only `+0.10%` loop gain.)*

#### Phase 3C Revision: `IterativeUNet-FM` (Full-Network Loop + Feedback Priors)

* **File:** [`src/models/iterative_unet_fm.py`](./src/models/iterative_unet_fm.py) · **Config:** [`configs/phase3_iterative_unet_cifar10.yaml`](./configs/phase3_iterative_unet_cifar10.yaml)
* **Why:** Wraps the **entire** multi-scale U-Net inside the weight-tied loop (`96.9%` shared params, **`99.96%` of gradients** flow through the loop — zero bypass skips!). At each loop `k=1..T`, recomputes `TimeGatedMultiScalePrior` on the previous clean estimate `x_hat_1^(k-1)` and feeds `[x_t, x_hat_1^(k-1), priors(x_hat_1^(k-1))]` back in.
* **Result:** Best CIFAR-10 Flow-Matching loss across all architectures (**`0.1770`**) and **`sharpness_ratio=0.9804`** with **42% fewer parameters (`3.44M`)** and **`+4.97%` val loop gain** (`t1=0.1872 → t2=0.1784 → t3=0.1779`).

#### Phase 3H/3I Revision: Latent `LoopedConvNeXt-FM` (`5.94M` / `28.13M`, `arXiv:2612.37755`)

* **File:** [`src/models/looped_convnext_fm.py`](./src/models/looped_convnext_fm.py) · **Configs:** [`phase3h`](./configs/phase3h_latent_convnext_flowers128.yaml) · [`phase3i`](./configs/phase3i_latent_convnext30m_flowers128.yaml) · [`final_long_image`](./configs/final_long_image_convnext28m_flowers128.yaml)
* **Why:** Replaces $O(N^2)$ self-attention in `ImageLoopDiT` with weight-tied `MultiModalConvNeXtCore` (`7×7` depthwise Conv2d + `GRN` + AdaLN + `loop_step_embed`) in frozen `SD-VAE` `16×16×4` latent space.
* **Result:** Beat parameter-matched `Looped-DiT` (`5.86M`) on every `DINOv2-FID` metric (`5.94M`: `0.9490` vs `0.9705` at `2.0×` cold speed); scaling `4.73×` to **`28.13M` with `bptt_steps=2`** cut VRAM **`-30.9%` (`11.22 → 7.75 GB`)** and achieved **`DINOv2-FID 0.9191`** (`S=8, T=4` matching `4×` compute `S=32, T=4`: `0.9197`, `Sharp=0.9826`) in just `2,250` updates.

---

### Phase 4: Audio Spectrogram & Neural Latent Generation (`AudioLoopDiT` & `LoopedConvNeXt1DFM`)

* **File:** [`src/models/audio_loop_dit.py`](./src/models/audio_loop_dit.py)
* **Task:** Class-conditional generation of normalized `64×64` log-Mel spectrograms anchored by frozen classical **HPSS** envelopes.
* **Params:** `2.62M` (standard) · `~14M` (deep config).
* **Design:** **Directly reuses Phase 3's `ImageLoopDiT` engine** with `in_channels=1`, `prior_channels=2`. At every denoising step, `HPSSPrior` decomposes the noisy spectrogram into harmonic (horizontal) and percussive (vertical) envelopes, which are patch-embedded and re-injected at every internal loop `k=1..T` via `LoopedBlock.injector`.
* **Phase 4B / Final Audio Winner (`EnCodec 24 kHz` + `LoopedConvNeXt1DFM`):** Replaces Mel/Griffin-Lim/speech-HiFi-GAN with frozen **`facebook/encodec_24khz`** continuous latents (`[128, 128]`, 75 Hz, **`-82.0%` SC** and **`-66.1%` Mel L1** vs. Griffin-Lim) generated by **`LoopedConvNeXt1DFM`** (`12.71M`, `bptt_steps=2`, **`2.78 GB` VRAM**, **`-37.6%`** monotonic 4-loop gain) in [`src/models/looped_convnext_fm.py`](./src/models/looped_convnext_fm.py) and [`src/utils/vocoder.py`](./src/utils/vocoder.py).

![Phase 1-4 Quantitative Benchmarks](./docs/figures/phase1_to_4_benchmarks.jpg)

---

### Phase 5: Cross-Modal Synthesis & Visual-Scene-to-Audio Capstone

* **5.1 Synthesis Dashboard ([`scripts/visualize_loops.py`](./scripts/visualize_loops.py)):** Aggregates `metrics.jsonl` across Phases 1–4 to compare normalized refinement `L_t / L_1`, optimal loop depth `T*`, recurrent core gradient norms, and single-GPU peak VRAM.
* **5.2 Visual-Scene-to-Audio Pipeline ([`scripts/demo_scene_to_audio.py`](./scripts/demo_scene_to_audio.py)):** Chains Phase 3 `ImageLoopDiT` → frozen **`SobelFilter` edge-energy bridge** → Phase 4 `AudioLoopDiT`. Visual scene class maps semantically to an acoustic class, while mean Sobel edge energy smoothly modulates acoustic CFG sharpness across `[1.5, 2.8]`.

![Phase 5.2 Visual-Scene-to-Audio Storyboard](./docs/figures/scene_to_audio_storyboard.jpg)

---

### Phase 6: Single Unified Multi-Modal Architecture (`UnifiedAetherLoop`)

* **File:** [`src/models/unified_aetherloop.py`](./src/models/unified_aetherloop.py)
* **Configs:** [`configs/phase6_unified_aetherloop.yaml`](./configs/phase6_unified_aetherloop.yaml) (2.72M smoke) · [`configs/phase6_unified_hq.yaml`](./configs/phase6_unified_hq.yaml) (**15.32M HQ**)
* **Core Innovation:** **Literally ONE shared `LoopedBlock`** (`UnifiedLoopedCore`, `InputInjector`, `GatedResidualUpdate`) executes all **four distinct tasks** via task-embedding conditioning (`TASK_TO_ID`) and optional causal attention masking:

```mermaid
flowchart TB
    subgraph Adapters_In["Lightweight Preludes (total adapters = 4.0% in 15.3M HQ)"]
        I1["image_cls: PatchEmbed(p=2) + [CLS]\n+ VisionPrior anchor"]
        I2["image_gen: PatchEmbed(p=2)\n+ t_emb + y_emb"]
        I3["audio_gen: PatchEmbed(p=4)\n+ HPSS anchor + t_emb + y_emb"]
        I4["text_gen: CharEmbed + PosEmbed\n(causal=True mask)"]
    end

    subgraph Shared["SINGLE Shared LoopedBlock (96.0% of params = 14.70M)"]
        CORE["InputInjector -> UnifiedLoopedCore (3 × AdaLN Blocks) -> GatedResidualUpdate\nWeight-tied × T=3 (effective 9 Transformer layers)"]
    end

    subgraph Adapters_Out["Lightweight Codas"]
        O1["cls_coda: LN + Linear -> 10 logits"]
        O2["image_gen_coda: SmoothUnpatchifyCoda\n(Linear + residual 3×3 Conv2d×3)"]
        O3["audio_gen_coda: SmoothUnpatchifyCoda\n(Linear + residual 3×3 Conv2d×3)"]
        O4["text_coda: LN + Linear -> vocab logits"]
    end

    I1 & I2 & I3 & I4 --> CORE
    CORE --> O1 & O2 & O3 & O4
```

* **Key Upgrades in `UnifiedAetherLoop` HQ:**
  * **`SmoothUnpatchifyCoda`:** Follows `UnpatchifyCoda` with a zero-initialized residual 3×3 `Conv2d` refinement block (`Conv -> GroupNorm -> SiLU -> Conv -> GroupNorm -> SiLU -> Conv`), eliminating 4×4 / 2×2 patch boundary seams (audio seam ratio reached **`1.0009`**; image seam ratio dropped **`3.20 → 1.22`**).
  * **2nd-Order Heun ODE Sampler (`sampler="heun"`):** Predictor–corrector integration reduces discretization error vs. 1st-order Euler for both images and spectrograms.
  * **Native FP16 Tensor Cores on Turing GPU (`GradScaler`):** Benchmarked **4.0× faster** (`257 ms/step` vs `1,034 ms/step`) and **38% less VRAM** than software-emulated `bfloat16` on Quadro RTX 5000.
  * **Logit-Normal Timestep Sampling + EMA (`0.995`):** Focuses flow-matching updates on the informative mid-trajectory `t ∈ [0.2, 0.8]` and stabilizes generated samples.
* **ConvNeXt V2 Option (`core_type="convnext"`, Phase 6M):** Swaps the shared Transformer core for `MultiModalConvNeXtCore` (`12.94M`, `94.5%` shared) using GAP classification, 2D DW-Conv for images/audio, and strict causal 1D DW-Conv + cumulative GRN for text ([`configs/phase6m_unified_convnext_latent.yaml`](./configs/phase6m_unified_convnext_latent.yaml)).

![Phase 6 HQ Multi-Modal Outputs](./docs/figures/unified_aetherloop_hq_samples.jpg)

---

### Phase 8: Identity-Preserving Pretrained Looped Seq2Seq (`LoopedT5Seq2Seq`)

* **File:** [`src/models/looped_seq2seq.py`](./src/models/looped_seq2seq.py) · **Trainer:** [`scripts/train_seq2seq.py`](./scripts/train_seq2seq.py) · **Configs:** [`phase8`](./configs/phase8_looped_t5_seq2seq.yaml) · [`phase8b`](./configs/phase8b_looped_t5_dinov2_v2t.yaml) · [`final_long_seq2seq`](./configs/final_long_seq2seq_t5_dinov2.yaml)
* **Architecture:** Splits pretrained `t5-small` (`63.1M`) encoder into `Prelude (1) -> Core (4 × T) -> Coda (1)` with **exact `0.0` init identity** (pass `t=1` untouched; `t >= 2` gated by zero-init `tanh(loop_alpha)` + `h_0` injection + `PerLoopLoRALinear`), `bptt_steps=2`, `train_loop_range`, and continuous **`ModalityPrefixProjector`** (`vision_tokens` from `SD-VAE` or frozen **`DINOv2-Small`**, and `audio_tokens` from Mel/EnCodec).
* **Extrapolation Design:** `share_loop_alpha=True` (and optional `share_loop_lora=True`) ensures parameters trained on `T ∈ [2, 6]` apply cleanly to deeper test-time loops (`T = 8, 12`).

---

## 4. End-to-End Summary Table

| Phase | Model Class | Core Network | Classical Anchor / Codec | Input → Output | Loss / Objective | Params (Std / Deep-HQ) |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **1** | `VisionIGSL` | `MultiScaleConvCore` (dilated CNN + GAP) | Sobel + Hessian + Laplacian | `[B, C, H, W]` → flow `[B, 2, H, W]` | Deep-sup Flow + Recon L1 | `163K` / deep `~0.6M` |
| **2** | `DualSpaceLoopedOCR` | `VisionIGSL` + `CrossAttnTransformerCore` (bidir) | Sobel + Hessian + Laplacian | `[B, 3, 32, 128]` → text `[B, L, V]` | Flow + Image + Masked CE | `1.60M` / deep `~4.8M` |
| **3** | `ImageLoopDiT` | `LoopedDiTCore` (`AdaLNDiTBlock`) | Optional Vision priors / `SD-VAE` | `[B, C, H, W]` → velocity `[B, C, H, W]` | Deep-sup Flow MSE | `2.63M` / `5.86M` |
| **3H/3I** | `LoopedConvNeXtFM` | `MultiModalConvNeXtCore` (`7×7` DW + `GRN`) | Frozen `SD-VAE` (`16×16×4`) | `[B, 4, 16, 16]` → RGB `128×128` | Deep-sup Flow MSE (`bptt=2`) | `5.94M` / **`28.13M`** |
| **4** | `AudioLoopDiT` | Reuses `ImageLoopDiT` | `HPSSPrior` (H/P envelopes) | `[B, 1, 64, 64]` → velocity `[B, 1, 64, 64]` | Deep-sup Flow MSE | `2.62M` / deep `~14M` |
| **4B** | `LoopedConvNeXt1DFM` | `MultiModalConvNeXtCore` (1D DW + `GRN`) | Frozen **`EnCodec 24 kHz`** (`[128, 128]`) | `[B, 128, 128]` → `24 kHz` WAV | Deep-sup Flow MSE (`bptt=2`) | **`12.71M`** |
| **5.2** | Scene-to-Audio Pipeline | Phase 3 → `SobelFilter` → Phase 4 | Sobel edge-energy CFG bridge | Class ID → RGB + Mel spectrogram | Inference-only capstone | `2.63M + 2.62M` |
| **6 / 6M** | `UnifiedAetherLoop` | **Single** `AdaLN` or `ConvNeXt V2` Core | Vision priors + `HPSSPrior` | Image / Mel / Text → Cls / RGB / Mel / Text | Round-robin CE + Flow MSE | `2.72M` / `12.94M`–`15.42M` |
| **8 / 8B** | `LoopedT5Seq2Seq` | Pretrained `t5-small` + `PerLoopLoRALinear` | `SD-VAE` / `DINOv2-Small` prefix | `[vis/aud/txt]` → text sequence | Seq2Seq CE (`bptt=2`, `share_alpha`) | **`63.1M`** (`4–7%` train) |

---

## 5. Reproducibility, Logging & Testing Architecture

* **Configuration (`configs/`):** Every hyperparameter lives in YAML inheriting from `configs/base.yaml` (no hardcoded magic numbers). Ready-to-run VS Code launch profiles for all phases live in [`.vscode/launch.json`](./.vscode/launch.json).
* **Artifacts (`outputs/<phase>/<run>_<timestamp>/`, git-ignored):** Every run snapshots `config.yaml`, `train.log`, `metrics.csv`, `metrics.jsonl`, `checkpoints/{best,last}.pt`, and high-DPI JPG plots (`loss_curves.jpg`, `per_loop_loss.jpg`, `metrics_overview.jpg`, `samples/epoch_XXX.jpg`).
* **Numerical Safety (`src/utils/numerics.py`):** Global L2 norm clipping, per-loop `core_grad_norm` monitoring, `NonFiniteGuard` safe-skip protection, and `float32` `F.grid_sample` / `eigh` guards.
* **Unit Tests (`tests/`):** Every architectural block and utility is covered by `pytest` checks for shape invariance across $T \in \{1, 2, 4\}$, finite gradients, CPU/CUDA parity, and non-empty artifact export.
