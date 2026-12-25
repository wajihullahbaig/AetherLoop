"""Unit tests for Milestone 4.2: AudioLoopDiT with frozen HPSS anchoring."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.core import DeepSupervisionLoss
from src.models import AudioLoopDiT, compute_flow_matching_targets
from src.utils import amp_autocast, clip_and_check_gradients, load_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE4_CONFIG = REPO_ROOT / "configs" / "phase4_audio_loop.yaml"


@pytest.mark.parametrize("num_loops", [1, 2, 4])
@pytest.mark.parametrize("use_hpss", [True, False])
def test_audio_loop_dit_shape_invariance_and_finite_grads(
    num_loops: int, use_hpss: bool
) -> None:
    """AudioLoopDiT preserves shapes and finite gradients across T in {1, 2, 4}."""
    set_global_seed(42)
    model = AudioLoopDiT(
        mel_bins=32,
        time_frames=32,
        patch_size=4,
        d_model=64,
        n_heads=4,
        ffn_mult=2,
        core_depth=1,
        default_num_loops=4,
        num_classes=8,
        use_hpss_anchor=use_hpss,
        hpss_kernel=5,
        check_finite=True,
    )

    mel_clean = torch.randn(2, 1, 32, 32).clamp(-1.0, 1.0)
    labels = torch.tensor([0, 5], dtype=torch.long)
    mel_t, t, v_target = compute_flow_matching_targets(mel_clean)

    out = model(mel_t, t, labels, num_loops=num_loops, return_all_outputs=True)
    assert out.final_velocity.shape == (2, 1, 32, 32)
    assert len(out.loop_velocities) == num_loops

    loss = DeepSupervisionLoss(loss_fn=nn.MSELoss())(out.loop_velocities, v_target).total_loss
    loss.backward()

    health = clip_and_check_gradients(model, max_norm=1.0, core_module=model.core)
    assert health.is_finite is True
    assert health.total_norm > 0.0
    assert health.core_norm is not None


def test_audio_loop_dit_from_config_and_sampling() -> None:
    """AudioLoopDiT loads from phase4 YAML and generates finite spectrograms with progression."""
    set_global_seed(11)
    cfg = load_config(
        PHASE4_CONFIG,
        overrides=[
            "model.mel_bins=32",
            "model.time_frames=32",
            "model.d_model=64",
            "model.n_heads=4",
            "model.ffn_mult=2",
            "model.core_depth=1",
            "priors.hpss_kernel=5",
        ],
    )
    model = AudioLoopDiT.from_config(cfg)
    model.eval()

    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    gen = model.sample(labels, num_steps=4, num_loops=2, cfg_scale=2.0)
    assert gen.shape == (4, 1, 32, 32)
    assert torch.isfinite(gen).all()
    assert gen.min().item() >= -1.0 and gen.max().item() <= 1.0

    final_mel, loop_prog = model.sample_with_loop_progression(
        labels, num_steps=4, num_loops=2, cfg_scale=2.0
    )
    assert final_mel.shape == (4, 1, 32, 32)
    assert len(loop_prog) == 2


def test_audio_loop_dit_cpu_cuda_parity_and_bf16() -> None:
    """CPU and CUDA AudioLoopDiT match closely and stay finite under bfloat16."""
    set_global_seed(77)
    cpu_model = AudioLoopDiT(
        mel_bins=32,
        time_frames=32,
        patch_size=4,
        d_model=64,
        n_heads=4,
        ffn_mult=2,
        core_depth=1,
        default_num_loops=2,
        num_classes=8,
        class_dropout_prob=0.0,
        use_hpss_anchor=True,
        hpss_kernel=5,
    )
    cpu_model.eval()

    x_cpu = torch.randn(2, 1, 32, 32)
    t_cpu = torch.tensor([0.3, 0.7])
    y_cpu = torch.tensor([1, 4], dtype=torch.long)
    out_cpu = cpu_model(x_cpu, t_cpu, y_cpu, return_all_outputs=True)

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; verified CPU path.")

    cuda_model = copy.deepcopy(cpu_model).to("cuda")
    out_cuda = cuda_model(
        x_cpu.to("cuda"), t_cpu.to("cuda"), y_cpu.to("cuda"), return_all_outputs=True
    )
    assert torch.allclose(
        out_cpu.final_velocity, out_cuda.final_velocity.cpu(), atol=1e-3, rtol=1e-3
    )

    with amp_autocast(torch.device("cuda"), "bfloat16"):
        out_bf16 = cuda_model(
            x_cpu.to("cuda"), t_cpu.to("cuda"), y_cpu.to("cuda"), return_all_outputs=True
        )
    assert torch.isfinite(out_bf16.final_velocity).all()
