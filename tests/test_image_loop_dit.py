"""Unit tests for Milestone 3.2: ImageLoopDiT Flow-Matching model."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.core import DeepSupervisionLoss
from src.models import ImageLoopDiT, compute_flow_matching_targets
from src.utils import amp_autocast, clip_and_check_gradients, load_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE3_CONFIG = REPO_ROOT / "configs" / "phase3_image_loop_dit.yaml"


@pytest.mark.parametrize("num_loops", [1, 2, 4, 8])
def test_image_loop_dit_shape_invariance_and_finite_grads(num_loops: int) -> None:
    """ImageLoopDiT preserves shapes and finite gradients across T in {1, 2, 4, 8}."""
    set_global_seed(42)
    model = ImageLoopDiT(
        in_channels=3,
        image_size=32,
        patch_size=4,
        d_model=64,
        n_heads=4,
        ffn_mult=2,
        core_depth=1,
        default_num_loops=4,
        num_classes=10,
        check_finite=True,
    )

    x_clean = torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0)
    labels = torch.tensor([0, 7], dtype=torch.long)
    x_t, t, v_target = compute_flow_matching_targets(x_clean)

    out = model(x_t, t, labels, num_loops=num_loops, return_all_outputs=True)
    assert out.final_velocity.shape == (2, 3, 32, 32)
    assert len(out.loop_velocities) == num_loops
    for vel in out.loop_velocities:
        assert vel.shape == (2, 3, 32, 32)
        assert torch.isfinite(vel).all()

    criterion = DeepSupervisionLoss(loss_fn=nn.MSELoss(), schedule="exponential")
    res = criterion(out.loop_velocities, v_target)
    res.total_loss.backward()

    health = clip_and_check_gradients(model, max_norm=1.0, core_module=model.core)
    assert health.is_finite is True
    assert health.total_norm > 0.0
    assert health.core_norm is not None


def test_image_loop_dit_from_config_priors_and_sampling() -> None:
    """ImageLoopDiT loads from YAML, supports classical priors, and samples with CFG + loop progression."""
    set_global_seed(11)
    cfg = load_config(
        PHASE3_CONFIG,
        overrides=["model.d_model=64", "model.n_heads=4", "model.ffn_mult=2"],
    )
    model = ImageLoopDiT.from_config(cfg, prior_channels=0)
    model.eval()

    labels = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    gen = model.sample(labels, num_steps=4, num_loops=4, cfg_scale=2.0)
    assert gen.shape == (4, 3, 32, 32)
    assert torch.isfinite(gen).all()
    assert gen.min().item() >= -1.0 and gen.max().item() <= 1.0

    final_imgs, loop_prog = model.sample_with_loop_progression(
        labels, num_steps=4, num_loops=4, cfg_scale=2.0
    )
    assert final_imgs.shape == (4, 3, 32, 32)
    assert len(loop_prog) == 4
    for est in loop_prog:
        assert est.shape == (4, 3, 32, 32)
        assert torch.isfinite(est).all()

    # Optional classical prior anchor conditioning
    model_prior = ImageLoopDiT.from_config(cfg, prior_channels=6)
    x_t = torch.randn(2, 3, 32, 32)
    t = torch.rand(2)
    priors = torch.randn(2, 6, 32, 32)
    out_p = model_prior(x_t, t, labels[:2], priors=priors, return_all_outputs=True)
    assert out_p.final_velocity.shape == (2, 3, 32, 32)
    assert torch.isfinite(out_p.final_velocity).all()


def test_image_loop_dit_cpu_cuda_parity_and_bf16() -> None:
    """CPU and CUDA ImageLoopDiT match closely and remain finite under bfloat16."""
    set_global_seed(77)
    cpu_model = ImageLoopDiT(
        in_channels=3,
        image_size=32,
        patch_size=4,
        d_model=64,
        n_heads=4,
        ffn_mult=2,
        core_depth=1,
        default_num_loops=4,
        num_classes=10,
        class_dropout_prob=0.0,
    )
    cpu_model.eval()

    x_cpu = torch.randn(2, 3, 32, 32)
    t_cpu = torch.tensor([0.25, 0.75])
    y_cpu = torch.tensor([3, 8], dtype=torch.long)
    out_cpu = cpu_model(x_cpu, t_cpu, y_cpu, return_all_outputs=True)
    assert torch.isfinite(out_cpu.final_velocity).all()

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
