"""Unit tests for Milestone 3: PerLoopLoRALinear and identity-preserving LoopedT5Seq2Seq."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from transformers import T5Config, T5ForConditionalGeneration

from src.core import PerLoopLoRALinear
from src.models import LoopedT5Seq2Seq


def _tiny_t5_config() -> T5Config:
    return T5Config(
        vocab_size=64,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=6,
        num_decoder_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )


def _build_tiny_looped_t5(
    *,
    bptt_steps: int | None = None,
    train_loop_range: tuple[int, int] | None = None,
) -> tuple[LoopedT5Seq2Seq, T5ForConditionalGeneration]:
    torch.manual_seed(0)
    cfg = _tiny_t5_config()
    model = LoopedT5Seq2Seq(
        config_override=cfg,
        prelude_layers=1,
        coda_layers=1,
        default_num_loops=4,
        max_loops=16,
        train_loop_range=train_loop_range,
        bptt_steps=bptt_steps,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        apply_encoder_lora=True,
        apply_decoder_lora=True,
        freeze_base=True,
        vision_in_dim=4,
        audio_in_dim=16,
    )
    torch.manual_seed(0)
    base = T5ForConditionalGeneration(cfg)
    return model, base


def test_per_loop_lora_identity_at_init() -> None:
    """PerLoopLoRALinear matches base linear exactly at initialization (B=0)."""
    lin = nn.Linear(16, 12)
    lora = PerLoopLoRALinear(lin, rank=4, alpha=8.0, max_loops=8, freeze_base=True)
    x = torch.randn(2, 5, 16)
    base_out = lin(x)
    for t in (0, 1, 4, 8):
        lora.set_active_loop(t)
        assert torch.equal(lora(x), base_out)


def test_looped_t5_exact_init_identity_against_base() -> None:
    """At step 0, LoopedT5Seq2Seq matches untouched base T5 identically for T=1 and T=4."""
    model, base = _build_tiny_looped_t5()
    model.eval()
    base.eval()

    input_ids = torch.randint(2, 60, (2, 10))
    attention_mask = torch.ones_like(input_ids)
    labels = torch.randint(2, 60, (2, 5))

    with torch.no_grad():
        base_out = base(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        for num_loops in (1, 2, 4, 6):
            loop_out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                num_loops=num_loops,
            )
            enc_diff = (
                loop_out.encoder_hidden_states - base_out.encoder_last_hidden_state
            ).abs().max().item()
            logits_diff = (loop_out.logits - base_out.logits).abs().max().item()
            assert enc_diff == 0.0, f"T={num_loops} encoder init diff={enc_diff}"
            assert logits_diff == 0.0, f"T={num_loops} logits init diff={logits_diff}"


@pytest.mark.parametrize("num_loops", [1, 2, 4, 6])
def test_looped_t5_multimodal_shape_invariance(num_loops: int) -> None:
    """Shape invariance across T in {1, 2, 4, 6} for text, vision prefix, and audio prefix."""
    model, _ = _build_tiny_looped_t5()
    model.eval()
    b = 2
    input_ids = torch.randint(2, 60, (b, 8))
    mask = torch.ones_like(input_ids)
    labels = torch.randint(2, 60, (b, 4))
    vis = torch.randn(b, 6, 4)
    aud = torch.randn(b, 5, 16)

    out_txt = model(input_ids, mask, labels=labels, num_loops=num_loops)
    assert out_txt.encoder_hidden_states.shape == (b, 8, 32)
    assert out_txt.logits.shape == (b, 4, 64)

    out_vis = model(input_ids, mask, labels=labels, vision_tokens=vis, num_loops=num_loops)
    assert out_vis.encoder_hidden_states.shape == (b, 6 + 8, 32)
    assert out_vis.logits.shape == (b, 4, 64)

    out_aud = model(input_ids, mask, labels=labels, audio_tokens=aud, num_loops=num_loops)
    assert out_aud.encoder_hidden_states.shape == (b, 5 + 8, 32)
    assert out_aud.logits.shape == (b, 4, 64)


def test_looped_t5_finite_grads_with_bptt_and_projectors() -> None:
    """Gradients flow finitely through loop gates, LoRA, and modality projectors under BPTT."""
    model, _ = _build_tiny_looped_t5(bptt_steps=2, train_loop_range=(2, 4))
    # Slightly perturb loop_alpha so pass t>1 contributes active gradients to LoRA/loop_gate too
    with torch.no_grad():
        model.loop_alpha.fill_(0.05)

    model.train()
    b = 2
    input_ids = torch.randint(2, 60, (b, 8))
    mask = torch.ones_like(input_ids)
    labels = torch.randint(2, 60, (b, 4))
    vis = torch.randn(b, 4, 4)
    aud = torch.randn(b, 3, 16)

    out = model(
        input_ids,
        mask,
        labels=labels,
        vision_tokens=vis,
        audio_tokens=aud,
        num_loops=5,
        return_all_outputs=True,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert len(out.loop_hidden_states) == 5
    assert len(out.loop_losses) == 5
    for early_h in out.loop_hidden_states[:3]:
        assert not early_h.requires_grad
    for late_h in out.loop_hidden_states[3:]:
        assert late_h.requires_grad

    out.loss.backward()
    assert model.loop_alpha.grad is not None and torch.isfinite(model.loop_alpha.grad).all()
    assert model.inject_alpha.grad is not None and torch.isfinite(model.inject_alpha.grad).all()
    assert model.vision_proj is not None and model.vision_proj.proj[1].weight.grad is not None
    assert model.audio_proj is not None and model.audio_proj.proj[1].weight.grad is not None
    assert model.loop_alpha.grad.abs().sum().item() > 0.0

    # Frozen base weights must NOT receive gradients
    assert model.t5.encoder.block[0].layer[0].SelfAttention.q.weight.grad is None


def test_looped_t5_shared_alpha_extrapolates_beyond_train_loops() -> None:
    """Shared loop_alpha preserves 0.0 init identity and yields non-zero delta at T=6 > T=4."""
    model, base = _build_tiny_looped_t5(train_loop_range=(2, 4))
    assert model.loop_alpha.numel() == 1
    model.eval()
    base.eval()

    input_ids = torch.randint(2, 60, (2, 8))
    mask = torch.ones_like(input_ids)
    with torch.no_grad():
        base_h = base.encoder(input_ids=input_ids, attention_mask=mask).last_hidden_state
        h_init_6, _, _, _ = model.encode_looped(input_ids, mask, num_loops=6)
        assert (h_init_6 - base_h).abs().max().item() == 0.0

        # Once loop_alpha is opened during training on T in [2,4], T=6 must extrapolate further
        model.loop_alpha.fill_(0.1)
        model.loop_gate.bias.fill_(0.5)
        h_4, _, _, _ = model.encode_looped(input_ids, mask, num_loops=4)
        h_6, _, _, _ = model.encode_looped(input_ids, mask, num_loops=6)
        extrap_delta = (h_6 - h_4).abs().max().item()
        assert extrap_delta > 1e-4, f"Expected T=6 extrapolation delta > 1e-4, got {extrap_delta}"


def test_looped_t5_generate_extrapolation() -> None:
    """generate() decodes cleanly at T=1, 4, 6 with text and vision prefixes."""
    model, _ = _build_tiny_looped_t5()
    model.eval()
    input_ids = torch.randint(2, 60, (2, 7))
    mask = torch.ones_like(input_ids)
    vis = torch.randn(2, 4, 4)
    for num_loops in (1, 4, 6):
        gen = model.generate(input_ids, mask, vision_tokens=vis, num_loops=num_loops, max_new_tokens=4)
        assert gen.shape[0] == 2 and gen.shape[1] >= 2
