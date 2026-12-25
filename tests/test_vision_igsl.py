"""Unit tests for Milestone 1.2: VisionIGSL with differentiable F.grid_sample warp head."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.core import DeepSupervisionLoss
from src.models import VisionIGSL, warp_image
from src.utils import amp_autocast, clip_and_check_gradients, load_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE1_CONFIG = REPO_ROOT / "configs" / "phase1_vision_igsl.yaml"


def test_warp_image_identity_flow() -> None:
    """Zero displacement flow reproduces the input image exactly."""
    set_global_seed(7)
    img = torch.randn(2, 3, 24, 24)
    zero_flow = torch.zeros(2, 2, 24, 24)
    warped = warp_image(img, zero_flow)
    assert warped.shape == img.shape
    assert torch.allclose(warped, img, atol=1e-5)


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_vision_igsl_shape_invariance_and_deep_supervision_grads(num_loops: int) -> None:
    """VisionIGSL preserves output shapes and finite gradients across T in {1, 2, 4}."""
    set_global_seed(42)
    model = VisionIGSL(
        in_channels=3,
        hidden_channels=16,
        default_num_loops=4,
        num_pyramid_levels=3,
        num_groups=4,
        check_finite=True,
    )
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    gt_flow = torch.randn(2, 2, 32, 32) * 0.1

    out = model(
        x,
        num_loops=num_loops,
        return_all_outputs=True,
        return_hidden_states=True,
    )

    assert out.final_flow.shape == (2, 2, 32, 32)
    assert out.final_warped.shape == (2, 3, 32, 32)
    assert len(out.loop_flows) == num_loops
    assert len(out.loop_warped) == num_loops
    assert len(out.hidden_states) == num_loops

    # Near-identity WarpHead starts with small bounded displacement and finite grads.
    assert out.final_flow.abs().max().item() < 0.05
    assert torch.isfinite(out.final_warped).all()

    criterion = DeepSupervisionLoss(loss_fn=nn.SmoothL1Loss(), schedule="exponential")
    ds_res = criterion(out.loop_flows, gt_flow)
    # Combine flow supervision + warped image loss to verify grads through F.grid_sample.
    total_loss = ds_res.total_loss + out.final_warped.pow(2).mean() * 0.01
    total_loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    health = clip_and_check_gradients(model, max_norm=1.0, core_module=model.core)
    assert health.is_finite is True
    assert health.core_norm is not None


def test_vision_igsl_from_config_and_static_ablation() -> None:
    """VisionIGSL instantiates cleanly from phase1_vision_igsl.yaml (both rewarp modes)."""
    cfg = load_config(PHASE1_CONFIG, overrides=["model.hidden_channels=16", "model.num_groups=4"])
    model_rewarp = VisionIGSL.from_config(cfg)

    cfg_static = load_config(
        PHASE1_CONFIG,
        overrides=[
            "model.hidden_channels=16",
            "model.num_groups=4",
            "model.use_iterative_rewarp=false",
        ],
    )
    model_static = VisionIGSL.from_config(cfg_static)

    # Identical parameter count regardless of loop count or iterative re-warping toggle.
    params_a = sum(p.numel() for p in model_rewarp.parameters())
    params_b = sum(p.numel() for p in model_static.parameters())
    assert params_a == params_b
    assert params_a > 0

    x = torch.randn(2, 3, 24, 24)
    out_a = model_rewarp(x, num_loops=4, return_all_outputs=False)
    out_b = model_static(x, num_loops=4, return_all_outputs=False)
    assert len(out_a.loop_flows) == 1
    assert out_a.final_warped.shape == (2, 3, 24, 24)
    assert out_b.final_warped.shape == (2, 3, 24, 24)


def test_vision_igsl_cpu_cuda_parity_and_bf16() -> None:
    """CPU and CUDA VisionIGSL outputs match closely and stay finite under bfloat16."""
    set_global_seed(123)
    cpu_model = VisionIGSL(
        in_channels=3,
        hidden_channels=16,
        default_num_loops=4,
        num_groups=4,
    )
    # Perturb WarpHead slightly so flow is non-zero and exercises F.grid_sample meaningfully.
    with torch.no_grad():
        cpu_model.loop_engine.coda.out_proj.weight.fill_(0.02)

    x_cpu = torch.randn(2, 3, 24, 24)
    out_cpu = cpu_model(x_cpu, num_loops=4, return_all_outputs=True)
    assert torch.isfinite(out_cpu.final_flow).all()
    assert torch.isfinite(out_cpu.final_warped).all()

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; verified CPU path.")

    cuda_model = copy.deepcopy(cpu_model).to("cuda")
    x_cuda = x_cpu.to("cuda")
    out_cuda = cuda_model(x_cuda, num_loops=4, return_all_outputs=True)

    assert torch.allclose(out_cpu.final_flow, out_cuda.final_flow.cpu(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        out_cpu.final_warped, out_cuda.final_warped.cpu(), atol=1e-4, rtol=1e-4
    )

    with amp_autocast(torch.device("cuda"), "bfloat16"):
        out_bf16 = cuda_model(x_cuda, num_loops=4, return_all_outputs=True)
    assert torch.isfinite(out_bf16.final_flow).all()
    assert torch.isfinite(out_bf16.final_warped).all()
