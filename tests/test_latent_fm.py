"""Unit tests for Latent-Space IterativeUNet-FM (unclamped SD-VAE latent range)."""

from __future__ import annotations

import pytest
import torch

from src.models import IterativeUNetFM


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_latent_iterative_unet_shape_invariance_and_range(num_loops: int) -> None:
    model = IterativeUNetFM(
        in_channels=4,
        image_size=16,
        base_channels=16,
        cond_dim=32,
        num_heads=4,
        default_num_loops=num_loops,
        num_classes=10,
        use_time_gated_priors=False,
        clamp_range=6.0,
        est_clamp_range=6.0,
    )
    z = torch.randn(2, 4, 16, 16) * 1.5  # Deliberately exceeds [-1, 1]
    t = torch.rand(2)
    y = torch.tensor([0, 3], dtype=torch.long)

    out = model(z, t, y, return_all_outputs=True)
    assert out.final_velocity.shape == (2, 4, 16, 16)
    assert len(out.loop_velocities) == num_loops
    assert torch.isfinite(out.final_velocity).all()

    loss = out.final_velocity.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.core.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_latent_sampling_allows_values_outside_unit_interval() -> None:
    model = IterativeUNetFM(
        in_channels=4,
        image_size=16,
        base_channels=16,
        cond_dim=32,
        num_heads=4,
        default_num_loops=2,
        num_classes=10,
        use_time_gated_priors=False,
        clamp_range=6.0,
        est_clamp_range=6.0,
    ).eval()
    noise = torch.full((2, 4, 16, 16), 2.5)
    y = torch.tensor([1, 2], dtype=torch.long)
    samples, progs = model.sample_with_loop_progression(
        y, num_steps=2, cfg_scale=1.5, sampler="euler", noise=noise
    )
    assert samples.shape == (2, 4, 16, 16)
    assert len(progs) == 2
    # Must NOT have been clamped down to [-1, 1]
    assert samples.abs().max().item() > 1.2
    assert torch.isfinite(samples).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_latent_iterative_unet_cpu_cuda_parity() -> None:
    torch.manual_seed(0)
    cpu_m = IterativeUNetFM(
        in_channels=4,
        image_size=16,
        base_channels=16,
        cond_dim=32,
        num_heads=4,
        default_num_loops=2,
        num_classes=5,
        use_time_gated_priors=False,
        clamp_range=6.0,
        est_clamp_range=6.0,
    ).eval()
    cuda_m = IterativeUNetFM(
        in_channels=4,
        image_size=16,
        base_channels=16,
        cond_dim=32,
        num_heads=4,
        default_num_loops=2,
        num_classes=5,
        use_time_gated_priors=False,
        clamp_range=6.0,
        est_clamp_range=6.0,
    ).cuda().eval()
    cuda_m.load_state_dict(cpu_m.state_dict())

    z = torch.randn(2, 4, 16, 16)
    t = torch.tensor([0.2, 0.8])
    y = torch.tensor([0, 4], dtype=torch.long)
    with torch.no_grad():
        o_cpu = cpu_m(z, t, y).final_velocity
        o_gpu = cuda_m(z.cuda(), t.cuda(), y.cuda()).final_velocity.cpu()
    assert torch.allclose(o_cpu, o_gpu, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_latent_image_loop_dit_shape_and_range(num_loops: int) -> None:
    from src.models import ImageLoopDiT

    model = ImageLoopDiT(
        in_channels=4,
        image_size=16,
        patch_size=2,
        d_model=64,
        n_heads=4,
        core_depth=1,
        default_num_loops=num_loops,
        num_classes=10,
        clamp_range=6.0,
    ).eval()
    noise = torch.full((2, 4, 16, 16), 2.5)
    y = torch.tensor([0, 3], dtype=torch.long)
    out = model(noise, torch.tensor([0.2, 0.8]), y, return_all_outputs=True)
    assert out.final_velocity.shape == (2, 4, 16, 16)
    assert len(out.loop_velocities) == num_loops
    samples, progs = model.sample_with_loop_progression(
        y, num_steps=2, cfg_scale=1.5, sampler="euler", noise=noise
    )
    assert samples.abs().max().item() > 1.2
    assert len(progs) == num_loops
    assert torch.isfinite(samples).all()
