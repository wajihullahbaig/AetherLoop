# AGENTS.md — Collaborating LLM & Engineering Guidelines

This file defines strict rules for any LLM or engineer contributing to **Project AetherLoop**. For project motivation, open-source datasets, repository layout, and the roadmap, see [`README.md`](./README.md).

## 1. Execution Protocol (Iterative, Single-GPU)

1. **Work strictly on the current milestone** requested by the user (e.g., `0.1`, `0.2`, `1.1`, `3.1`). Never generate the entire codebase at once.
2. **Keep everything single-GPU friendly:** Default to `bfloat16` (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`), modular batch sizes, and compact parameter counts (15M–150M for experiments) unless otherwise specified.
3. **Reuse shared modules:** Always import from `src/core/` and `src/utils/` across Vision, OCR, Image Generation, and Audio. Do not duplicate looping, deep supervision, logging, or plotting logic inside modality scripts.
4. **Explain trade-offs briefly:** Whenever modifying loop depth $T$ or architecture blocks, note memory vs. compute trade-offs concisely.

## 2. Software Engineering Standards

* **Framework:** PyTorch $\ge 2.2$ with optional `torch.compile` support.
* **Configuration:** All hyperparameters, model dimensions, loop counts, and dataset paths live in YAML files under `configs/`. No magic numbers hardcoded inside `.py` files.
* **Type Safety & Tensor Shapes:** Use strict Python type hints (`typing`, `torch.Tensor`) and explicit tensor-shape docstrings (e.g., `# Input: [B, C, H, W] -> Output: [B, N, D]`).
* **Reproducibility:** Fix global seeds (`torch`, `numpy`, `random`) and copy the exact active YAML config into `outputs/<phase>/<run_name>_<timestamp>/config.yaml`.

## 3. Data & Size Constraints

* Use **open-source datasets only**, stored under `data/<modality>/` (git-ignored).
* **Strict cap: ≤ 1 GB per problem/phase.** If proposing a new dataset, cite its source URL and verify its approximate disk size in `README.md`.
* All download helpers belong in `scripts/download_data.py` with clean CLI flags (e.g., `--dataset cifar10`).

## 4. Mandatory Logging, Metrics & JPG Plotting

Terminal logs alone are not sufficient. Every training and evaluation script must write to `outputs/<phase>/<run_name>_<YYYYMMDD_HHMMSS>/`:

* **Text & Machine-Readable Logs:**
  * `train.log` (timestamped console + file log with epoch/step, loss, LR, ETA).
  * `metrics.csv` and `metrics.jsonl`.
* **Required Metrics:**
  * Total train/val loss **and** per-loop Deep Supervision losses ($L_{t=1}, \dots, L_{t=T}$).
  * Modality KPIs (e.g., warp endpoint error/IoU, CER/WER, FID/KID/SSIM/color stats, spectral convergence/L1/FAD).
  * System health: learning rate, gradient norms (especially across the recurrent core), peak GPU VRAM (MB), and throughput (samples/sec).
* **Automated JPG Plots (`plots/`):**
  * Use `matplotlib` with the non-interactive `Agg` backend (headless GPU safe).
  * Save high-DPI `.jpg` files updated periodically during training:
    * `plots/loss_curves.jpg`
    * `plots/per_loop_loss.jpg`
    * `plots/metrics_overview.jpg`
    * `plots/samples/epoch_XXX.jpg`

## 5. Testing & Verification

Every new architectural block or utility must include a lightweight `pytest` unit test under `tests/` verifying:

* **Shape invariance** across loop counts $T \in \{1, 2, 4\}$.
* **Finite gradients** (no `NaN` / `Inf`) through the recurrent loop.
* **CPU/CUDA parity** on a minimal synthetic batch.
* **Artifact generation** (for logger/plotter tests, verify CSV, JSONL, and JPG files are created non-empty in a temp directory).

Always pair generated implementation code with the exact `pytest` command to verify it.