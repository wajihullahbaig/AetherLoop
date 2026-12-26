"""Unit tests for Phase 3C IterativeUNetFM (full-network loop + feedback priors)."""

from __future__ import annotations

import pytest
import torch

from src.models import IterativeUNetFM


def _tiny_iter_unet() -> IterativeUNetFM:
    return IterativeUNetFM(
        in_channels=3,
        image_size=16,
        base_channels=16,
        cond_dim=32,
        num_heads=4,
        default_num_loops=2,
        num_classes=5,
        dropout=0.0,
        use_time_gated_priors=True,
    )


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_iterative_unet_shape_invariance(num_loops: int) -> None:
    model = _tiny_iter_unet()
    x = torch.randn(2, 3, 16, 16)
    t = torch.rand(2)
    y = torch.randint(0, 5, (2,))
    out = model(x, t, y, num_loops=num_loops, return_all_outputs=True)
    assert out.final_velocity.shape == (2, 3, 16, 16)
    assert len(out.loop_velocities) == num_loops


def test_iterative_unet_finite_grads_and_feedback_priors() -> None:
    model = _tiny_iter_unet()
    x = torch.randn(2, 3, 16, 16)
    t = torch.rand(2)
    y = torch.randint(0, 5, (2,))
    out = model(x, t, y, num_loops=3, return_all_outputs=True)
    loss = sum(v.pow(2).mean() for v in out.loop_velocities) / len(out.loop_velocities)
    loss.backward()

    core_grads = [p.grad for p in model.core.parameters() if p.grad is not None]
    assert len(core_grads) > 0
    for g in core_grads:
        assert torch.isfinite(g).all()
    assert model.refine_scale.grad is not None
    assert model.prior_module is not None
    assert model.prior_module.gate_mlp[1].weight.grad is not None


def test_iterative_unet_heun_sampling_and_progression() -> None:
    model = _tiny_iter_unet().eval()
    imgs, prog = model.sample_with_loop_progression(
        torch.tensor([0, 1]), num_steps=3, num_loops=3, cfg_scale=1.5, sampler="heun"
    )
    assert imgs.shape == (2, 3, 16, 16)
    assert torch.isfinite(imgs).all()
    assert imgs.min().item() >= -1.0 and imgs.max().item() <= 1.0
    assert len(prog) == 3


def test_iterative_unet_cpu_cuda_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(0)
    cpu_m = _tiny_iter_unet().eval()
    gpu_m = _tiny_iter_unet().to("cuda").eval()
    gpu_m.load_state_dict(cpu_m.state_dict())
    x = torch.randn(2, 3, 16, 16)
    t = torch.rand(2)
    y = torch.tensor([0, 2])
    c_out = cpu_m(x, t, y, num_loops=2, return_all_outputs=False).final_velocity
    g_out = gpu_m(x.to("cuda"), t.to("cuda"), y.to("cuda"), num_loops=2, return_all_outputs=False).final_velocity.cpu()
    assert torch.allclose(c_out, g_out, atol=1e-4, rtol=1e-4)
