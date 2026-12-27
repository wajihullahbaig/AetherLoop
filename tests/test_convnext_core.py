"""Unit tests for shared MultiModalConvNeXtCore, LoopedConvNeXtFM, and Unified ConvNeXt."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.core import GRN, AdaLNConvNeXtV2Block, MultiModalConvNeXtCore
from src.models import LoopedConvNeXtFM, UnifiedAetherLoop
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_tiny_convnext_fm(prior_channels: int = 0) -> LoopedConvNeXtFM:
    return LoopedConvNeXtFM(
        in_channels=4,
        image_size=8,
        patch_size=1,
        d_model=32,
        ffn_mult=2,
        core_depth=2,
        prelude_depth=1,
        coda_depth=1,
        kernel_size=5,
        default_num_loops=2,
        num_classes=6,
        prior_channels=prior_channels,
        clamp_range=6.0,
    )


def _build_tiny_unified_convnext() -> UnifiedAetherLoop:
    return UnifiedAetherLoop(
        d_model=32,
        n_heads=4,
        ffn_mult=2,
        core_depth=2,
        default_num_loops=2,
        core_type="convnext",
        conv_kernel_size=5,
        image_channels=3,
        image_size=16,
        image_patch_size=4,
        image_num_classes=5,
        use_vision_prior=True,
        mel_size=16,
        audio_patch_size=4,
        audio_num_classes=4,
        use_hpss_anchor=True,
        hpss_kernel=3,
        vocab_size=32,
        max_text_len=16,
        dropout=0.0,
    )


@pytest.mark.parametrize("num_loops", [1, 2, 4])
@pytest.mark.parametrize("prior_channels", [0, 2])
def test_looped_convnext_fm_shape_invariance(num_loops: int, prior_channels: int) -> None:
    """LoopedConvNeXtFM preserves output shapes across T in {1, 2, 4} with/without priors."""
    model = _build_tiny_convnext_fm(prior_channels=prior_channels)
    b = 2
    x_t = torch.randn(b, 4, 8, 8)
    t = torch.rand(b)
    y = torch.randint(0, 6, (b,))
    priors = torch.randn(b, prior_channels, 8, 8) if prior_channels > 0 else None

    out = model(x_t, t, y, priors=priors, num_loops=num_loops, return_all_outputs=True)
    assert out.final_velocity.shape == (b, 4, 8, 8)
    assert len(out.loop_velocities) == num_loops
    for v in out.loop_velocities:
        assert v.shape == (b, 4, 8, 8)
        assert torch.isfinite(v).all()


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_unified_convnext_shape_invariance(num_loops: int) -> None:
    """All four modalities maintain exact shapes for T in {1, 2, 4} with ConvNeXt core."""
    model = _build_tiny_unified_convnext()
    b = 2
    imgs = torch.rand(b, 3, 16, 16) * 2.0 - 1.0
    mels = torch.rand(b, 1, 16, 16) * 2.0 - 1.0
    t = torch.rand(b)
    y_img = torch.randint(0, 5, (b,))
    y_aud = torch.randint(0, 4, (b,))
    toks = torch.randint(0, 32, (b, 12))

    out_cls = model.forward_image_cls(imgs, num_loops=num_loops, return_all_outputs=True)
    assert out_cls.final_output.shape == (b, 5)
    assert len(out_cls.loop_outputs) == num_loops

    out_ig = model.forward_image_gen(imgs, t, y_img, num_loops=num_loops, return_all_outputs=True)
    assert out_ig.final_output.shape == (b, 3, 16, 16)
    assert len(out_ig.loop_outputs) == num_loops

    out_ag = model.forward_audio_gen(mels, t, y_aud, num_loops=num_loops, return_all_outputs=True)
    assert out_ag.final_output.shape == (b, 1, 16, 16)
    assert len(out_ag.loop_outputs) == num_loops

    out_txt = model.forward_text_gen(toks, num_loops=num_loops, return_all_outputs=True)
    assert out_txt.final_output.shape == (b, 12, 32)
    assert len(out_txt.loop_outputs) == num_loops


def test_grn_causal_strict_non_leakage() -> None:
    """Perturbing future tokens >= k causes zero change at positions < k in causal GRN."""
    torch.manual_seed(0)
    grn = GRN(dim=16)
    with torch.no_grad():
        grn.gamma.fill_(0.5)
        grn.beta.fill_(0.1)

    x1 = torch.randn(2, 12, 16)
    x2 = x1.clone()
    cutoff = 6
    x2[:, cutoff:, :] += 100.0

    y1 = grn(x1, causal=True)
    y2 = grn(x2, causal=True)
    diff = (y1[:, :cutoff, :] - y2[:, :cutoff, :]).abs().max().item()
    assert diff == 0.0, f"Causal leakage detected in GRN: max diff={diff}"


def test_unified_convnext_text_causal_non_leakage() -> None:
    """Perturbing token IDs >= k produces zero diff at positions < k in text_gen."""
    torch.manual_seed(42)
    model = _build_tiny_unified_convnext().eval()
    # Non-zero AdaLN & GRN weights ensure the convolutional + GRN path is active
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, GRN):
                m.gamma.normal_(0.0, 0.2)
                m.beta.normal_(0.0, 0.05)
            if isinstance(m, AdaLNConvNeXtV2Block):
                m.adaLN[1].weight.normal_(0.0, 0.05)
                m.adaLN[1].bias.normal_(0.0, 0.05)

    t1 = torch.randint(0, 32, (2, 12))
    t2 = t1.clone()
    cutoff = 7
    t2[:, cutoff:] = (t2[:, cutoff:] + 5) % 32

    with torch.no_grad():
        out1 = model.forward_text_gen(t1, num_loops=3, return_all_outputs=False).final_output
        out2 = model.forward_text_gen(t2, num_loops=3, return_all_outputs=False).final_output
    diff = (out1[:, :cutoff, :] - out2[:, :cutoff, :]).abs().max().item()
    assert diff == 0.0, f"Causal leakage detected in Unified ConvNeXt text_gen: max diff={diff}"


def test_convnext_finite_gradients() -> None:
    """Gradients flow finitely through both LoopedConvNeXtFM and Unified ConvNeXt cores."""
    fm = _build_tiny_convnext_fm()
    x_t = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 6, (2,))
    fm_loss = sum(v.pow(2).mean() for v in fm(x_t, t, y, num_loops=3).loop_velocities)
    fm_loss.backward()
    fm_grads = [p.grad for p in fm.core.parameters() if p.grad is not None]
    assert len(fm_grads) > 0
    for g in fm_grads:
        assert torch.isfinite(g).all()

    uni = _build_tiny_unified_convnext()
    imgs = torch.rand(2, 3, 16, 16) * 2.0 - 1.0
    mels = torch.rand(2, 1, 16, 16) * 2.0 - 1.0
    t2 = torch.rand(2)
    y_img = torch.randint(0, 5, (2,))
    y_aud = torch.randint(0, 4, (2,))
    toks = torch.randint(0, 32, (2, 10))
    uni_loss = (
        uni.forward_image_cls(imgs, num_loops=2).final_output.pow(2).mean()
        + uni.forward_image_gen(imgs, t2, y_img, num_loops=2).final_output.pow(2).mean()
        + uni.forward_audio_gen(mels, t2, y_aud, num_loops=2).final_output.pow(2).mean()
        + uni.forward_text_gen(toks, num_loops=2).final_output.pow(2).mean()
    )
    uni_loss.backward()
    uni_grads = [p.grad for p in uni.core.parameters() if p.grad is not None]
    assert len(uni_grads) > 0
    for g in uni_grads:
        assert torch.isfinite(g).all()


def test_convnext_fp16_grn_no_overflow() -> None:
    """GRN handles large FP16 activations cleanly without NaN/Inf overflow."""
    grn = GRN(dim=16)
    x = torch.full((2, 8, 16), 300.0, dtype=torch.float16)  # 300^2 > FP16 max (65504)
    y_bidir = grn(x, causal=False)
    y_causal = grn(x, causal=True)
    assert y_bidir.dtype == torch.float16 and torch.isfinite(y_bidir).all()
    assert y_causal.dtype == torch.float16 and torch.isfinite(y_causal).all()


def test_convnext_cpu_cuda_parity() -> None:
    """CPU and CUDA forward passes match within tolerance on identical weights."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(0)
    cpu_fm = _build_tiny_convnext_fm().eval()
    cuda_fm = _build_tiny_convnext_fm().to("cuda").eval()
    cuda_fm.load_state_dict(cpu_fm.state_dict())

    x_t = torch.randn(2, 4, 8, 8)
    t = torch.tensor([0.2, 0.7])
    y = torch.tensor([1, 3])
    out_cpu = cpu_fm(x_t, t, y, num_loops=2, return_all_outputs=False).final_velocity
    out_cuda = cuda_fm(
        x_t.to("cuda"), t.to("cuda"), y.to("cuda"), num_loops=2, return_all_outputs=False
    ).final_velocity.cpu()
    assert torch.allclose(out_cpu, out_cuda, atol=1e-4, rtol=1e-4)

    cpu_uni = _build_tiny_unified_convnext().eval()
    cuda_uni = _build_tiny_unified_convnext().to("cuda").eval()
    cuda_uni.load_state_dict(cpu_uni.state_dict())
    toks = torch.randint(0, 32, (2, 10))
    uc = cpu_uni.forward_text_gen(toks, num_loops=2, return_all_outputs=False).final_output
    ug = cuda_uni.forward_text_gen(toks.to("cuda"), num_loops=2, return_all_outputs=False).final_output.cpu()
    assert torch.allclose(uc, ug, atol=1e-4, rtol=1e-4)


def test_convnext_samplers_and_progression() -> None:
    """Euler, Heun, and sample_with_loop_progression return valid bounded tensors."""
    fm = _build_tiny_convnext_fm().eval()
    labels = torch.tensor([0, 2])
    s_euler = fm.sample(labels, num_steps=3, num_loops=2, cfg_scale=2.0, sampler="euler")
    s_heun = fm.sample(labels, num_steps=3, num_loops=2, cfg_scale=2.0, sampler="heun")
    s_prog, prog = fm.sample_with_loop_progression(
        labels, num_steps=3, num_loops=3, cfg_scale=2.0, sampler="heun"
    )
    for tensor in (s_euler, s_heun, s_prog):
        assert tensor.shape == (2, 4, 8, 8)
        assert torch.isfinite(tensor).all()
        assert tensor.min().item() >= -6.0 and tensor.max().item() <= 6.0
    assert len(prog) == 3
    for p in prog:
        assert p.shape == (2, 4, 8, 8)
        assert torch.isfinite(p).all()


def test_phase3h_and_phase6m_configs_param_budgets() -> None:
    """YAML configs build cleanly with expected parameter-matched & shared-core budgets."""
    cfg_3h = load_config(REPO_ROOT / "configs" / "phase3h_latent_convnext_flowers128.yaml")
    m_3h = LoopedConvNeXtFM.from_config(cfg_3h)
    p_3h = sum(p.numel() for p in m_3h.parameters())
    assert 5_500_000 <= p_3h <= 6_200_000, f"Unexpected Phase 3H param count: {p_3h:,}"

    cfg_6m = load_config(REPO_ROOT / "configs" / "phase6m_unified_convnext_latent.yaml")
    m_6m = UnifiedAetherLoop.from_config(cfg_6m, vocab_size=65, audio_num_classes=50)
    stats = m_6m.parameter_breakdown()
    shared_frac = stats["shared_loop_engine_params"] / stats["total_params"]
    assert shared_frac >= 0.90, f"Expected >=90% shared core, got {shared_frac:.3%}"
    assert isinstance(m_6m.core, MultiModalConvNeXtCore)
