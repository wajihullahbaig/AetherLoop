"""Unit tests for Milestone 1.1: frozen classical vision priors (Sobel, Hessian, Laplacian pyramid)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.priors import (
    GaussianLaplacianPyramid,
    HessianFilter,
    SobelFilter,
    VisionPriorExtractor,
)
from src.utils import amp_autocast, load_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE1_CONFIG = REPO_ROOT / "configs" / "phase1_vision_igsl.yaml"


def test_vision_priors_have_zero_trainable_parameters() -> None:
    """All classical vision prior modules must be strictly frozen (0 trainable params)."""
    modules = [
        SobelFilter(),
        HessianFilter(include_components=False),
        HessianFilter(include_components=True),
        GaussianLaplacianPyramid(num_levels=3),
        VisionPriorExtractor(num_pyramid_levels=3, use_sobel=True, use_hessian=True),
    ]
    for mod in modules:
        trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        total = sum(p.numel() for p in mod.parameters())
        assert trainable == 0
        assert total == 0


def test_sobel_and_hessian_mathematical_sanity() -> None:
    """Constant images give zero edges/curvature; vertical step edge triggers gx >> gy."""
    sobel = SobelFilter()
    hessian = HessianFilter(include_components=False)

    const_img = torch.full((2, 3, 16, 16), 0.5)
    sobel_const = sobel(const_img)
    hess_const = hessian(const_img)

    assert sobel_const.shape == (2, 3, 16, 16)
    assert hess_const.shape == (2, 2, 16, 16)
    assert torch.allclose(sobel_const[:, :2], torch.zeros_like(sobel_const[:, :2]), atol=1e-6)
    assert torch.allclose(hess_const, torch.zeros_like(hess_const), atol=1e-6)

    # Create a vertical step edge (left half 0.0, right half 1.0).
    step_img = torch.zeros(1, 1, 16, 16)
    step_img[:, :, :, 8:] = 1.0
    step_sobel = sobel(step_img)
    gx_energy = step_sobel[:, 0].abs().sum().item()
    gy_energy = step_sobel[:, 1].abs().sum().item()
    assert gx_energy > 1.0
    assert gy_energy == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("shape", [(2, 1, 32, 32), (2, 3, 31, 37)])
@pytest.mark.parametrize("num_levels", [1, 3, 4])
def test_laplacian_pyramid_shapes_and_reconstruction(
    shape: tuple[int, int, int, int], num_levels: int
) -> None:
    """Laplacian pyramid handles even/odd spatial dimensions and reconstructs the input."""
    set_global_seed(17)
    pyr = GaussianLaplacianPyramid(num_levels=num_levels)
    x = torch.randn(*shape)

    out = pyr(x)
    assert len(out.gaussian) == num_levels
    assert len(out.laplacian) == num_levels
    assert out.gaussian[0].shape == shape
    assert out.laplacian[0].shape == shape

    reconstructed = pyr.reconstruct(out.laplacian)
    assert reconstructed.shape == shape
    assert torch.allclose(reconstructed, x, atol=1e-5, rtol=1e-5)

    stacked = pyr.stacked_full_res(x)
    assert stacked.shape == (shape[0], shape[1] * num_levels, shape[2], shape[3])
    assert torch.isfinite(stacked).all()


def test_vision_prior_extractor_from_config_and_gradients() -> None:
    """VisionPriorExtractor loads cleanly from phase1 YAML and preserves finite input grads."""
    set_global_seed(42)
    cfg = load_config(PHASE1_CONFIG)
    p_cfg = cfg["priors"]
    extractor = VisionPriorExtractor(
        num_pyramid_levels=p_cfg["num_pyramid_levels"],
        use_sobel=p_cfg["use_sobel"],
        use_hessian=p_cfg["use_hessian"],
        include_hessian_components=p_cfg["include_hessian_components"],
        pyramid_on_luminance=p_cfg["pyramid_on_luminance"],
        input_channels=cfg["model"]["in_channels"],
    )

    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    priors = extractor(x)
    assert priors.shape == (2, extractor.out_channels, 32, 32)
    assert extractor.out_channels == 3 + 2 + 3  # Sobel(3) + Hessian(2) + Laplacian(3)
    assert torch.isfinite(priors).all()

    priors.pow(2).mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0


def test_vision_prior_extractor_cpu_cuda_parity_and_bf16() -> None:
    """CPU and CUDA prior extraction match closely, and bfloat16 autocast stays finite."""
    set_global_seed(123)
    extractor_cpu = VisionPriorExtractor(num_pyramid_levels=3)
    x_cpu = torch.randn(2, 3, 24, 24)
    out_cpu = extractor_cpu(x_cpu)
    assert torch.isfinite(out_cpu).all()

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; verified CPU path.")

    extractor_cuda = VisionPriorExtractor(num_pyramid_levels=3).to("cuda")
    x_cuda = x_cpu.to("cuda")
    out_cuda = extractor_cuda(x_cuda)
    assert torch.allclose(out_cpu, out_cuda.cpu(), atol=1e-4, rtol=1e-4)

    with amp_autocast(torch.device("cuda"), "bfloat16"):
        out_bf16 = extractor_cuda(x_cuda)
    assert out_bf16.shape == out_cuda.shape
    assert torch.isfinite(out_bf16).all()
