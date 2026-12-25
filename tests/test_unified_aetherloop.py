"""Unit tests for Phase 6: UnifiedAetherLoop multi-modal architecture & text dataset."""

from __future__ import annotations

import pytest
import torch

from src.data import CharTextDataset, CharTokenizer
from src.models import UnifiedAetherLoop


def _build_tiny_unified_model() -> UnifiedAetherLoop:
    return UnifiedAetherLoop(
        d_model=32,
        n_heads=4,
        ffn_mult=2,
        core_depth=1,
        default_num_loops=2,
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
    )


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_unified_shape_invariance_across_loops(num_loops: int) -> None:
    """All four modalities maintain exact output shapes for T in {1, 2, 4}."""
    model = _build_tiny_unified_model()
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


def test_unified_finite_gradients_through_shared_core() -> None:
    """Gradients from all four tasks flow finitely through the single shared core."""
    model = _build_tiny_unified_model()
    b = 2
    imgs = torch.rand(b, 3, 16, 16) * 2.0 - 1.0
    mels = torch.rand(b, 1, 16, 16) * 2.0 - 1.0
    t = torch.rand(b)
    y_img = torch.randint(0, 5, (b,))
    y_aud = torch.randint(0, 4, (b,))
    toks = torch.randint(0, 32, (b, 10))

    loss = (
        model.forward_image_cls(imgs, num_loops=2).final_output.pow(2).mean()
        + model.forward_image_gen(imgs, t, y_img, num_loops=2).final_output.pow(2).mean()
        + model.forward_audio_gen(mels, t, y_aud, num_loops=2).final_output.pow(2).mean()
        + model.forward_text_gen(toks, num_loops=2).final_output.pow(2).mean()
    )
    loss.backward()

    core_grads = [p.grad for p in model.core.parameters() if p.grad is not None]
    assert len(core_grads) > 0
    for g in core_grads:
        assert torch.isfinite(g).all()


def test_unified_sampling_and_text_generation() -> None:
    """sample_images, sample_audio, and generate_text return valid bounded tensors."""
    model = _build_tiny_unified_model().eval()
    imgs = model.sample_images(torch.tensor([0, 1]), num_steps=2, num_loops=2, cfg_scale=1.5)
    assert imgs.shape == (2, 3, 16, 16)
    assert torch.isfinite(imgs).all()
    assert imgs.min().item() >= -1.0 and imgs.max().item() <= 1.0

    mels = model.sample_audio(torch.tensor([0, 2]), num_steps=2, num_loops=2, cfg_scale=1.5)
    assert mels.shape == (2, 1, 16, 16)
    assert torch.isfinite(mels).all()

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    gen = model.generate_text(prompt, max_new_tokens=5, num_loops=2)
    assert gen.shape == (1, 8)


def test_unified_cpu_cuda_parity() -> None:
    """CPU and CUDA forward passes match within tolerance on identical weights."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(0)
    cpu_model = _build_tiny_unified_model().eval()
    cuda_model = _build_tiny_unified_model().to("cuda").eval()
    cuda_model.load_state_dict(cpu_model.state_dict())

    imgs = torch.rand(2, 3, 16, 16) * 2.0 - 1.0
    cpu_out = cpu_model.forward_image_cls(imgs, num_loops=2, return_all_outputs=False).final_output
    cuda_out = cuda_model.forward_image_cls(imgs.to("cuda"), num_loops=2, return_all_outputs=False).final_output.cpu()
    assert torch.allclose(cpu_out, cuda_out, atol=1e-4, rtol=1e-4)


def test_char_text_dataset_roundtrip() -> None:
    """CharTokenizer & CharTextDataset encode/decode cleanly."""
    sample = "Hello AetherLoop! " * 10
    tok = CharTokenizer(sample)
    ids = tok.encode("Hello")
    assert tok.decode(ids) == "Hello"
    ds = CharTextDataset(sample, seq_len=16, split="train", tokenizer=tok)
    item = ds[0]
    assert item["input_ids"].shape == (16,)
    assert item["target_ids"].shape == (16,)


def test_unified_spatial_refine_and_heun_sampler() -> None:
    """SmoothUnpatchifyCoda + 2nd-order Heun sampler produce finite bounded outputs."""
    model = UnifiedAetherLoop(
        d_model=32,
        n_heads=4,
        ffn_mult=2,
        core_depth=1,
        default_num_loops=2,
        image_channels=3,
        image_size=16,
        image_patch_size=2,
        image_num_classes=5,
        use_vision_prior=True,
        mel_size=16,
        audio_patch_size=4,
        audio_num_classes=4,
        use_hpss_anchor=True,
        hpss_kernel=3,
        use_spatial_refine=True,
        refine_channels=16,
        vocab_size=32,
        max_text_len=16,
    ).eval()
    imgs = model.sample_images(torch.tensor([0, 1]), num_steps=3, sampler="heun", cfg_scale=2.0)
    assert imgs.shape == (2, 3, 16, 16)
    assert torch.isfinite(imgs).all()
    mels = model.sample_audio(torch.tensor([0, 2]), num_steps=3, sampler="heun", cfg_scale=2.0)
    assert mels.shape == (2, 1, 16, 16)
    assert torch.isfinite(mels).all()
