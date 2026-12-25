"""Unit tests for NaN/Inf numerical stability guards across activations, losses, and grads."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.core import DeepSupervisionLoss, LoopedBlock
from src.utils import (
    NonFiniteError,
    NonFiniteGuard,
    assert_finite,
    clip_and_check_gradients,
    set_global_seed,
)


def _make_tiny_looped_model(check_finite: bool = True) -> LoopedBlock:
    return LoopedBlock(
        prelude=nn.Linear(8, 16),
        core=nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16)),
        coda=nn.Linear(16, 4),
        hidden_dim=16,
        default_num_loops=4,
        check_finite=check_finite,
    )


def test_assert_finite_diagnostics() -> None:
    """assert_finite passes clean tensors and reports exact NaN/Inf counts on bad ones."""
    clean = torch.randn(3, 4)
    assert torch.equal(assert_finite(clean, name="clean"), clean)

    corrupted = torch.tensor([1.0, float("nan"), float("inf"), float("-inf")])
    with pytest.raises(NonFiniteError, match=r"nan=1, inf=2"):
        assert_finite(corrupted, name="corrupted_tensor")


def test_looped_block_catches_non_finite_loop_state() -> None:
    """LoopedBlock(check_finite=True) pinpoints the exact loop step that turns non-finite."""
    set_global_seed(10)

    class ExplodingCore(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            if self.calls == 3:
                return torch.full_like(x, float("nan"))
            return x * 0.1

    model = LoopedBlock(
        prelude=nn.Linear(8, 16),
        core=ExplodingCore(),
        coda=nn.Linear(16, 4),
        hidden_dim=16,
        default_num_loops=4,
        check_finite=True,
    )
    with pytest.raises(NonFiniteError, match="loop_state_t3"):
        model(torch.randn(2, 5, 8), num_loops=4)


def test_deep_supervision_catches_non_finite_loop_loss() -> None:
    """DeepSupervisionLoss(check_finite=True) pinpoints which loop depth produced NaN/Inf."""
    criterion = DeepSupervisionLoss(loss_fn=nn.MSELoss(), check_finite=True)
    target = torch.zeros(2, 4)
    preds = [
        torch.ones(2, 4),
        torch.full((2, 4), float("inf")),
        torch.ones(2, 4),
    ]
    with pytest.raises(NonFiniteError, match="loop_loss_t2"):
        criterion(preds, target)


def test_non_finite_guard_skips_corrupted_step_and_aborts_on_limit() -> None:
    """NonFiniteGuard clips healthy grads, skips NaN grads without modifying weights, and aborts."""
    set_global_seed(42)
    model = _make_tiny_looped_model(check_finite=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    guard = NonFiniteGuard(max_consecutive_bad_steps=2, raise_on_exceed=True)

    # 1) Healthy step updates weights and reports global + core grad norms.
    x = torch.randn(2, 6, 8)
    target = torch.randn(2, 6, 4)
    out = model(x, num_loops=4, return_all_outputs=True)
    loss = DeepSupervisionLoss(nn.MSELoss())(out, target).total_loss
    assert guard.check_loss(loss)
    loss.backward()

    stepped, health = guard.step_or_skip(
        optimizer, model, max_grad_norm=0.5, core_module=model.core
    )
    assert stepped is True
    assert health.is_finite is True
    assert health.total_norm > 0.0
    assert health.core_norm is not None and health.core_norm > 0.0
    assert guard.consecutive_bad_steps == 0

    # 2) Corrupted gradient step is skipped cleanly and leaves weights untouched.
    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer.zero_grad(set_to_none=True)
    out2 = model(x, num_loops=4, return_all_outputs=True)
    out2.final_output.pow(2).mean().backward()
    # Inject a NaN into one core parameter gradient.
    next(model.core.parameters()).grad.fill_(float("nan"))

    stepped_bad, health_bad = guard.step_or_skip(
        optimizer, model, max_grad_norm=0.5, core_module=model.core
    )
    assert stepped_bad is False
    assert health_bad.is_finite is False
    assert len(health_bad.bad_params) >= 1
    assert guard.consecutive_bad_steps == 1
    assert guard.total_skipped_steps == 1

    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, snapshot[name]), f"Weight {name} changed on skipped step!"

    # 3) Second consecutive bad step hits max_consecutive_bad_steps=2 and raises NonFiniteError.
    with pytest.raises(NonFiniteError, match="Aborting training after 2 consecutive"):
        guard.check_loss(torch.tensor(float("nan")), context="train_loss")


def test_clip_and_check_gradients_cuda() -> None:
    """Gradient finiteness check and norm computation work identically on CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available.")

    set_global_seed(99)
    model = _make_tiny_looped_model(check_finite=True).to("cuda")
    x = torch.randn(2, 4, 8, device="cuda")
    out = model(x, num_loops=4, return_all_outputs=True)
    out.final_output.pow(2).mean().backward()

    health = clip_and_check_gradients(model, max_norm=1.0, core_module=model.core)
    assert health.is_finite is True
    assert health.total_norm > 0.0
    assert health.core_norm is not None and health.core_norm > 0.0
