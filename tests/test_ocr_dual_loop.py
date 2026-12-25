"""Unit tests for Milestone 2.2: DualSpaceLoopedOCR and AutoregressiveOCRBaseline."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.core import DeepSupervisionLoss
from src.data import OCRTokenizer, compute_warp_epe
from src.models import (
    AutoregressiveOCRBaseline,
    DualSpaceLoopedOCR,
    apply_random_token_mask,
)
from src.utils import amp_autocast, clip_and_check_gradients, load_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE2_CONFIG = REPO_ROOT / "configs" / "phase2_ocr_dual.yaml"


def _token_ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def test_apply_random_token_mask() -> None:
    """Random token masking masks at least one slot per row and leaves others intact."""
    set_global_seed(7)
    tok = OCRTokenizer()
    tokens = torch.stack([tok.encode("TOTAL $12.50", 16), tok.encode("AETHER", 16)], dim=0)
    masked, mask_bool = apply_random_token_mask(tokens, mask_token_id=tok.MASK_ID)

    assert masked.shape == tokens.shape
    assert mask_bool.dtype == torch.bool
    assert mask_bool.any(dim=1).all()
    assert (masked[mask_bool] == tok.MASK_ID).all()
    assert torch.equal(masked[~mask_bool], tokens[~mask_bool])


@pytest.mark.parametrize("text_loops", [1, 2, 4])
@pytest.mark.parametrize("vis_loops", [1, 2])
def test_dual_space_ocr_shape_invariance_and_finite_grads(
    text_loops: int, vis_loops: int
) -> None:
    """DualSpaceLoopedOCR preserves shapes and finite gradients across vision/text loop counts."""
    set_global_seed(42)
    tok = OCRTokenizer()
    model = DualSpaceLoopedOCR(
        vocab_size=tok.vocab_size,
        max_text_len=16,
        in_channels=3,
        vision_hidden_channels=16,
        vision_num_loops=2,
        vision_num_groups=4,
        d_model=64,
        n_heads=4,
        ffn_mult=2,
        text_num_loops=4,
        dropout=0.0,
        check_finite=True,
    )

    x = torch.randn(2, 3, 32, 128)
    gt_flow = torch.randn(2, 2, 32, 128) * 0.1
    targets = torch.stack([tok.encode("VISION", 16), tok.encode("LOOP-42", 16)], dim=0)
    masked_tokens, _ = apply_random_token_mask(targets, mask_token_id=tok.MASK_ID)

    out = model(
        x,
        masked_tokens,
        vision_num_loops=vis_loops,
        text_num_loops=text_loops,
        return_all_outputs=True,
    )

    assert out.vision_output.final_warped.shape == (2, 3, 32, 128)
    assert len(out.vision_output.loop_flows) == vis_loops
    assert out.final_logits.shape == (2, 16, tok.vocab_size)
    assert len(out.loop_logits) == text_loops

    flow_ds = DeepSupervisionLoss(loss_fn=compute_warp_epe)(out.vision_output.loop_flows, gt_flow)
    text_ds = DeepSupervisionLoss(loss_fn=_token_ce_loss)(out.loop_logits, targets)
    total_loss = flow_ds.total_loss + text_ds.total_loss
    total_loss.backward()

    health = clip_and_check_gradients(model, max_norm=1.0, core_module=model.core)
    assert health.is_finite is True
    assert health.total_norm > 0.0
    assert health.core_norm is not None and health.core_norm > 0.0


def test_dual_space_ocr_iterative_unmasking_and_from_config() -> None:
    """decode_iterative starts all-masked, progressively unmasks to 0 masks, and loads from YAML."""
    set_global_seed(11)
    tok = OCRTokenizer()
    cfg = load_config(
        PHASE2_CONFIG,
        overrides=[
            "model.vision_hidden_channels=16",
            "model.vision_num_groups=4",
            "model.d_model=64",
            "model.n_heads=4",
        ],
    )
    model = DualSpaceLoopedOCR.from_config(cfg, vocab_size=tok.vocab_size)
    model.eval()

    x = torch.randn(2, 3, 32, 128)
    res = model.decode_iterative(x, tok, unmask_steps=4)

    assert len(res.unmasking_history) == 5  # initial all-mask + 4 steps
    assert (res.unmasking_history[0] == tok.MASK_ID).all()
    assert not (res.unmasking_history[-1] == tok.MASK_ID).any()
    assert len(res.decoded_texts) == 2

    # Mask count decreases monotonically across unmasking steps.
    mask_counts = [int((step_toks == tok.MASK_ID).sum().item()) for step_toks in res.unmasking_history]
    assert mask_counts[0] == 32
    assert mask_counts[-1] == 0
    for a, b in zip(mask_counts, mask_counts[1:]):
        assert b <= a


def test_autoregressive_baseline_forward_and_greedy_decode() -> None:
    """AutoregressiveOCRBaseline trains cleanly with teacher forcing and decodes greedily."""
    set_global_seed(23)
    tok = OCRTokenizer()
    baseline = AutoregressiveOCRBaseline(
        vocab_size=tok.vocab_size,
        max_text_len=16,
        in_channels=3,
        d_model=64,
        n_heads=4,
        ffn_mult=2,
        num_layers=2,
        dropout=0.0,
    )
    x = torch.randn(2, 3, 32, 128)
    targets = torch.stack([tok.encode("RECEIPT", 16), tok.encode("CASH", 16)], dim=0)

    logits = baseline(x, targets)
    assert logits.shape == (2, 16, tok.vocab_size)
    loss = _token_ce_loss(logits, targets)
    loss.backward()
    health = clip_and_check_gradients(baseline, max_norm=1.0)
    assert health.is_finite is True

    baseline.eval()
    pred_toks, texts = baseline.decode_greedy(x, tok)
    assert pred_toks.shape == (2, 16)
    assert len(texts) == 2


def test_dual_space_ocr_cpu_cuda_parity_and_bf16() -> None:
    """CPU and CUDA DualSpaceLoopedOCR match closely and stay finite under bfloat16."""
    set_global_seed(99)
    tok = OCRTokenizer()
    cpu_model = DualSpaceLoopedOCR(
        vocab_size=tok.vocab_size,
        max_text_len=16,
        in_channels=3,
        vision_hidden_channels=16,
        vision_num_loops=2,
        vision_num_groups=4,
        d_model=64,
        n_heads=4,
        ffn_mult=2,
        text_num_loops=2,
        dropout=0.0,
    )
    cpu_model.eval()

    x_cpu = torch.randn(2, 3, 32, 128)
    masked_cpu = torch.full((2, 16), tok.MASK_ID, dtype=torch.long)
    out_cpu = cpu_model(x_cpu, masked_cpu, return_all_outputs=True)
    assert torch.isfinite(out_cpu.final_logits).all()

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; verified CPU path.")

    cuda_model = copy.deepcopy(cpu_model).to("cuda")
    x_cuda = x_cpu.to("cuda")
    masked_cuda = masked_cpu.to("cuda")
    out_cuda = cuda_model(x_cuda, masked_cuda, return_all_outputs=True)
    assert torch.allclose(
        out_cpu.final_logits, out_cuda.final_logits.cpu(), atol=1e-3, rtol=1e-3
    )

    with amp_autocast(torch.device("cuda"), "bfloat16"):
        out_bf16 = cuda_model(x_cuda, masked_cuda, return_all_outputs=True)
    assert torch.isfinite(out_bf16.final_logits).all()
