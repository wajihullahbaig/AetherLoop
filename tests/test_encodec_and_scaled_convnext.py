"""Unit tests for Milestone 4: EnCodecLatentCodec, LoopedConvNeXt1DFM, and scaled configs."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import EncodecConfig, EncodecModel

from src.models import LoopedConvNeXt1DFM, LoopedConvNeXtFM
from src.utils import EnCodecLatentCodec, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_tiny_convnext1d(
    *,
    bptt_steps: int | None = None,
    train_loop_range: tuple[int, int] | None = None,
) -> LoopedConvNeXt1DFM:
    return LoopedConvNeXt1DFM(
        in_channels=16,
        seq_len=24,
        d_model=32,
        ffn_mult=2,
        core_depth=2,
        kernel_size=5,
        default_num_loops=2,
        num_classes=5,
        bptt_steps=bptt_steps,
        train_loop_range=train_loop_range,
        clamp_range=6.0,
    )


def test_encodec_latent_codec_offline_roundtrip() -> None:
    """EnCodecLatentCodec encodes/decodes cleanly with frozen weights on tiny offline config."""
    cfg = EncodecConfig(
        num_filters=8,
        hidden_size=16,
        ratios=[4, 2, 2],
        sampling_rate=8000,
    )
    raw = EncodecModel(cfg)
    codec = EnCodecLatentCodec(codec_override=raw)
    assert all(not p.requires_grad for p in codec.parameters())

    wav = torch.randn(2, 1, 640)
    z = codec.encode_continuous(wav)
    assert z.ndim == 3 and z.shape[0] == 2 and z.shape[1] == 16
    assert torch.isfinite(z).all()

    recon = codec.decode_continuous(z)
    assert recon.shape[0] == 2 and recon.shape[1] == 1
    assert torch.isfinite(recon).all()
    assert recon.min().item() >= -1.0 and recon.max().item() <= 1.0


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_looped_convnext1d_shape_invariance(num_loops: int) -> None:
    """LoopedConvNeXt1DFM keeps [B, C, L] shape invariant across T in {1, 2, 4}."""
    model = _build_tiny_convnext1d()
    z_t = torch.randn(2, 16, 24)
    t = torch.rand(2)
    y = torch.randint(0, 5, (2,))
    out = model(z_t, t, y, num_loops=num_loops, return_all_outputs=True)
    assert out.final_velocity.shape == (2, 16, 24)
    assert len(out.loop_velocities) == num_loops
    for v in out.loop_velocities:
        assert v.shape == (2, 16, 24)
        assert torch.isfinite(v).all()


def test_looped_convnext1d_bptt_and_finite_grads() -> None:
    """Truncated BPTT and train_loop_range flow finite gradients through 1D core."""
    model = _build_tiny_convnext1d(bptt_steps=2, train_loop_range=(2, 4))
    # Perturb zero-init AdaLN so the core is active (simulating post-step-1 training)
    with torch.no_grad():
        for block in model.core.blocks:  # type: ignore[union-attr]
            block.adaLN[1].bias.fill_(0.2)
    model.train()
    z_t = torch.randn(2, 16, 24)
    t = torch.rand(2)
    y = torch.randint(0, 5, (2,))
    out = model(z_t, t, y, num_loops=5, return_all_outputs=True)
    assert len(out.loop_velocities) == 5
    loss = sum(v.pow(2).mean() for v in out.loop_velocities)
    loss.backward()
    for p in model.core.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert model.in_proj.weight.grad is not None and model.in_proj.weight.grad.abs().sum().item() > 0.0


def test_looped_convnext1d_bptt_fp16_amp_nonzero_core_grads() -> None:
    """Regression test: FP16 AMP + bptt_steps must clear autocast cache so core gets grads."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    model = _build_tiny_convnext1d(bptt_steps=2).to("cuda")
    model.train()
    z_t = torch.randn(4, 16, 24, device="cuda")
    t = torch.rand(4, device="cuda")
    y = torch.randint(0, 5, (4,), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(z_t, t, y, num_loops=4, return_all_outputs=True)
        loss = sum(v.pow(2).mean() for v in out.loop_velocities)
    loss.backward()
    core_nz = sum(
        1 for p in model.core.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0.0
    )
    assert core_nz > 0, "Core received zero gradients under FP16 AMP + bptt_steps!"


def test_looped_convnext1d_samplers_and_cuda_parity() -> None:
    """Euler/Heun sampling and CPU/CUDA parity hold for LoopedConvNeXt1DFM."""
    torch.manual_seed(0)
    cpu_m = _build_tiny_convnext1d().eval()
    labels = torch.tensor([0, 3])
    s_euler = cpu_m.sample(labels, num_steps=3, num_loops=2, cfg_scale=2.0, sampler="euler")
    s_heun = cpu_m.sample(labels, num_steps=3, num_loops=2, cfg_scale=2.0, sampler="heun")
    s_prog, prog = cpu_m.sample_with_loop_progression(labels, num_steps=3, num_loops=3, cfg_scale=2.0)
    assert s_euler.shape == (2, 16, 24) and torch.isfinite(s_euler).all()
    assert s_heun.shape == (2, 16, 24) and torch.isfinite(s_heun).all()
    assert s_prog.shape == (2, 16, 24) and len(prog) == 3

    if torch.cuda.is_available():
        cuda_m = _build_tiny_convnext1d().to("cuda").eval()
        cuda_m.load_state_dict(cpu_m.state_dict())
        z_t = torch.randn(2, 16, 24)
        t = torch.tensor([0.3, 0.7])
        oc = cpu_m(z_t, t, labels, num_loops=2, return_all_outputs=False).final_velocity
        og = cuda_m(z_t.to("cuda"), t.to("cuda"), labels.to("cuda"), num_loops=2, return_all_outputs=False).final_velocity.cpu()
        assert torch.allclose(oc, og, atol=1e-4, rtol=1e-4)


def test_phase4b_and_phase3i_configs_build_and_budgets() -> None:
    """Phase 4B and Phase 3I configs load cleanly with expected param budgets and BPTT."""
    cfg_4b = load_config(REPO_ROOT / "configs" / "phase4b_encodec_convnext_esc50.yaml")
    m_4b = LoopedConvNeXt1DFM.from_config(cfg_4b)
    p_4b = sum(p.numel() for p in m_4b.parameters())
    assert 10_000_000 <= p_4b <= 16_000_000, f"Unexpected Phase 4B params: {p_4b:,}"
    assert m_4b.loop_engine.bptt_steps == 2

    cfg_3i = load_config(REPO_ROOT / "configs" / "phase3i_latent_convnext30m_flowers128.yaml")
    m_3i = LoopedConvNeXtFM.from_config(cfg_3i)
    p_3i = sum(p.numel() for p in m_3i.parameters())
    assert 25_000_000 <= p_3i <= 32_000_000, f"Unexpected Phase 3I params: {p_3i:,}"
    assert m_3i.loop_engine.bptt_steps == 2
