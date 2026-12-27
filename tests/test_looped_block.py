"""Unit tests for Milestone 0.3: weight-tied LoopedBlock, input injection, and gated updates."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from src.core import (
    DeepSupervisionLoss,
    GatedResidualUpdate,
    InputInjector,
    LoopedBlock,
    compute_loop_weights,
)
from src.utils import amp_autocast, set_global_seed


def _build_sequence_looped_block(
    in_dim: int = 16,
    hidden_dim: int = 32,
    out_dim: int = 12,
    anchor_dim: int | None = None,
    injection_mode: str = "add",
    gate_mode: str = "residual",
    gradient_checkpointing: bool = False,
) -> LoopedBlock:
    """Build a lightweight sequence [B, N, D] LoopedBlock for testing."""
    prelude = nn.Linear(in_dim, hidden_dim)
    core = nn.Sequential(
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    coda = nn.Linear(hidden_dim, out_dim)
    return LoopedBlock(
        prelude=prelude,
        core=core,
        coda=coda,
        hidden_dim=hidden_dim,
        default_num_loops=4,
        channel_dim=-1,
        anchor_dim=anchor_dim,
        injection_mode=injection_mode,  # type: ignore[arg-type]
        gate_mode=gate_mode,  # type: ignore[arg-type]
        gradient_checkpointing=gradient_checkpointing,
    )


def _build_spatial_looped_block(
    in_channels: int = 3,
    hidden_channels: int = 16,
    out_channels: int = 2,
    anchor_channels: int | None = 6,
    injection_mode: str = "concat",
) -> LoopedBlock:
    """Build a lightweight 2D spatial [B, C, H, W] LoopedBlock for testing."""
    prelude = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
    core = nn.Sequential(
        nn.GroupNorm(4, hidden_channels),
        nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
    )
    coda = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)
    return LoopedBlock(
        prelude=prelude,
        core=core,
        coda=coda,
        hidden_dim=hidden_channels,
        default_num_loops=4,
        channel_dim=1,
        anchor_dim=anchor_channels,
        injection_mode=injection_mode,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("num_loops", [1, 2, 4, 8])
def test_sequence_shape_invariance_and_finite_gradients(num_loops: int) -> None:
    """Output shape is invariant and gradients are finite across T in {1, 2, 4, 8}."""
    set_global_seed(42)
    model = _build_sequence_looped_block(in_dim=16, hidden_dim=32, out_dim=10)
    x = torch.randn(3, 12, 16, requires_grad=True)

    out = model(
        x,
        num_loops=num_loops,
        return_all_outputs=True,
        return_hidden_states=True,
    )

    assert out.final_output.shape == (3, 12, 10)
    assert len(out.loop_outputs) == num_loops
    assert len(out.hidden_states) == num_loops
    assert torch.equal(out.final_output, out.loop_outputs[-1])

    for pred, state in zip(out.loop_outputs, out.hidden_states):
        assert pred.shape == (3, 12, 10)
        assert state.shape == (3, 12, 32)
        assert torch.isfinite(pred).all()
        assert torch.isfinite(state).all()

    loss = sum(pred.pow(2).mean() for pred in out.loop_outputs)
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_spatial_shape_invariance_and_anchor_injection(num_loops: int) -> None:
    """Spatial [B, C, H, W] LoopedBlock handles mismatched classical prior channels."""
    set_global_seed(7)
    model = _build_spatial_looped_block(
        in_channels=3,
        hidden_channels=16,
        out_channels=2,
        anchor_channels=6,
        injection_mode="concat",
    )
    x = torch.randn(2, 3, 16, 16)
    classical_prior = torch.randn(2, 6, 16, 16)

    out = model(
        x,
        num_loops=num_loops,
        anchor=classical_prior,
        return_all_outputs=True,
    )

    assert out.final_output.shape == (2, 2, 16, 16)
    assert len(out.loop_outputs) == num_loops
    loss = sum(p.pow(2).mean() for p in out.loop_outputs)
    loss.backward()

    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


@pytest.mark.parametrize("injection_mode", ["none", "add", "concat", "gated_add"])
@pytest.mark.parametrize("gate_mode", ["residual", "convex"])
def test_injection_and_gate_modes(injection_mode: str, gate_mode: str) -> None:
    """All combinations of injection_mode and gate_mode run cleanly with finite grads."""
    set_global_seed(11)
    model = _build_sequence_looped_block(
        in_dim=8,
        hidden_dim=16,
        out_dim=4,
        anchor_dim=6,
        injection_mode=injection_mode,
        gate_mode=gate_mode,
    )
    x = torch.randn(2, 5, 8)
    anchor = torch.randn(2, 5, 6)

    out = model(x, num_loops=4, anchor=anchor, return_all_outputs=False)
    assert out.final_output.shape == (2, 5, 4)
    assert len(out.loop_outputs) == 1
    assert out.hidden_states == []

    out.final_output.pow(2).mean().backward()
    assert torch.isfinite(out.final_output).all()


def test_dynamic_anchor_fn_and_gradient_checkpointing() -> None:
    """Dynamic anchor_fn (e.g. iterative grid_sample) and gradient checkpointing work."""
    set_global_seed(19)
    model = _build_sequence_looped_block(
        in_dim=8,
        hidden_dim=16,
        out_dim=4,
        anchor_dim=16,
        injection_mode="gated_add",
        gradient_checkpointing=True,
    )
    x = torch.randn(2, 6, 8)
    seen_steps: list[int] = []

    def dynamic_anchor(h_prev: torch.Tensor, step_idx: int) -> torch.Tensor:
        seen_steps.append(step_idx)
        return h_prev.detach() * 0.5

    out = model(x, num_loops=4, anchor_fn=dynamic_anchor, return_all_outputs=True)
    assert seen_steps == [1, 2, 3, 4]
    assert len(out.loop_outputs) == 4

    loss = sum(p.pow(2).mean() for p in out.loop_outputs)
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_cpu_cuda_parity() -> None:
    """CPU and CUDA forward/backward outputs match on a minimal synthetic batch."""
    set_global_seed(101)
    cpu_model = _build_sequence_looped_block(in_dim=12, hidden_dim=24, out_dim=8)
    x_cpu = torch.randn(2, 8, 12)
    anchor_cpu = torch.randn(2, 8, 24)

    out_cpu = cpu_model(x_cpu, num_loops=4, anchor=anchor_cpu, return_all_outputs=True)
    assert torch.isfinite(out_cpu.final_output).all()

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; verified CPU path.")

    cuda_model = copy.deepcopy(cpu_model).to("cuda")
    x_cuda = x_cpu.to("cuda")
    anchor_cuda = anchor_cpu.to("cuda")

    out_cuda = cuda_model(x_cuda, num_loops=4, anchor=anchor_cuda, return_all_outputs=True)
    assert torch.allclose(
        out_cpu.final_output,
        out_cuda.final_output.cpu(),
        atol=1e-4,
        rtol=1e-4,
    )

    # Also verify bfloat16 autocast stability on CUDA.
    with amp_autocast(torch.device("cuda"), "bfloat16"):
        out_bf16 = cuda_model(x_cuda, num_loops=4, anchor=anchor_cuda, return_all_outputs=True)
    assert torch.isfinite(out_bf16.final_output).all()


def test_validation_errors() -> None:
    """Invalid arguments raise informative ValueErrors."""
    with pytest.raises(ValueError, match="hidden_dim"):
        GatedResidualUpdate(hidden_dim=0)
    with pytest.raises(ValueError, match="injection_mode"):
        InputInjector(hidden_dim=16, mode="invalid")  # type: ignore[arg-type]

    model = _build_sequence_looped_block(in_dim=8, hidden_dim=16, out_dim=4)
    x = torch.randn(2, 4, 8)
    with pytest.raises(ValueError, match="num_loops"):
        model(x, num_loops=0)
    with pytest.raises(ValueError, match="at most one"):
        model(x, anchor=torch.randn(2, 4, 16), anchor_fn=lambda h, t: h)


@pytest.mark.parametrize(
    "schedule", ["uniform", "linear", "exponential", "final_only"]
)
@pytest.mark.parametrize("num_loops", [1, 2, 4, 8])
def test_deep_supervision_schedules_and_gradients(
    schedule: str, num_loops: int
) -> None:
    """DeepSupervisionLoss aggregates per-loop losses cleanly with finite gradients."""
    set_global_seed(77)
    model = _build_sequence_looped_block(in_dim=8, hidden_dim=16, out_dim=4)
    criterion = DeepSupervisionLoss(
        loss_fn=nn.MSELoss(),
        schedule=schedule,  # type: ignore[arg-type]
        decay=0.8,
        normalize=True,
    )

    x = torch.randn(2, 6, 8)
    target = torch.randn(2, 6, 4)

    out = model(x, num_loops=num_loops, return_all_outputs=True)
    result = criterion(out, target)

    assert result.total_loss.ndim == 0
    assert torch.isfinite(result.total_loss)
    assert len(result.per_loop_losses) == num_loops
    assert list(result.per_loop_losses.keys()) == [
        f"loop_loss_t{t}" for t in range(1, num_loops + 1)
    ]
    assert sum(result.weights) == pytest.approx(1.0)

    log_dict = result.to_log_dict()
    assert "loss" in log_dict
    assert log_dict["loss"] == pytest.approx(result.total_loss.item())

    result.total_loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_deep_supervision_custom_weights_and_validation() -> None:
    """Custom weights and invalid schedule configurations behave as expected."""
    weights = compute_loop_weights(
        num_loops=3, schedule="custom", custom_weights=[1.0, 2.0, 5.0], normalize=True
    )
    assert weights == pytest.approx([0.125, 0.25, 0.625])

    criterion = DeepSupervisionLoss(
        loss_fn=nn.L1Loss(),
        schedule="custom",
        custom_weights=[0.2, 0.8],
        normalize=True,
    )
    preds = [torch.zeros(2, 4), torch.ones(2, 4)]
    target = torch.ones(2, 4)
    res = criterion(preds, target)
    # L1(0, 1) = 1.0 (weight 0.2), L1(1, 1) = 0.0 (weight 0.8) -> total = 0.2
    assert res.total_loss.item() == pytest.approx(0.2)
    assert res.per_loop_losses["loop_loss_t1"] == pytest.approx(1.0)
    assert res.per_loop_losses["loop_loss_t2"] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="at least one"):
        criterion([], target)
    with pytest.raises(ValueError, match="Expected 3 custom weights"):
        compute_loop_weights(num_loops=3, schedule="custom", custom_weights=[1.0, 2.0])


def test_truncated_bptt_limits_grad_graph_and_updates_prelude() -> None:
    """Truncated BPTT detaches early steps while still updating prelude via h_0 injection."""
    set_global_seed(123)
    prelude = nn.Linear(8, 16)
    core = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16))
    coda = nn.Linear(16, 4)
    model = LoopedBlock(
        prelude=prelude,
        core=core,
        coda=coda,
        hidden_dim=16,
        default_num_loops=6,
        inject_prelude=True,
        bptt_steps=2,
    )
    model.train()
    x = torch.randn(2, 5, 8)
    target = torch.randn(2, 5, 4)
    out = model(x, num_loops=6, return_all_outputs=True, return_hidden_states=True)

    assert len(out.hidden_states) == 6
    assert len(out.loop_outputs) == 6
    for early_h in out.hidden_states[:4]:
        assert not early_h.requires_grad
    for late_h in out.hidden_states[4:]:
        assert late_h.requires_grad

    criterion = DeepSupervisionLoss(loss_fn=nn.MSELoss(), schedule="exponential", decay=0.8)
    res = criterion(out, target)
    res.total_loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
    assert model.prelude.weight.grad.abs().sum().item() > 0.0  # type: ignore[union-attr]


def test_train_loop_range_sampling_and_eval_extrapolation() -> None:
    """train_loop_range samples variable depth during training and uses fixed depth at eval."""
    set_global_seed(55)
    prelude = nn.Linear(8, 16)
    core = nn.Linear(16, 16)
    coda = nn.Linear(16, 4)
    model = LoopedBlock(
        prelude=prelude,
        core=core,
        coda=coda,
        hidden_dim=16,
        default_num_loops=4,
        train_loop_range=(2, 5),
    )
    x = torch.randn(2, 4, 8)

    model.train()
    seen_lengths = {len(model(x, return_all_outputs=True).loop_outputs) for _ in range(30)}
    assert seen_lengths.issubset({2, 3, 4, 5})
    assert len(seen_lengths) >= 2, f"Expected random loop variation, got {seen_lengths}"

    model.eval()
    for _ in range(5):
        assert len(model(x, return_all_outputs=True).loop_outputs) == 4
    assert len(model(x, num_loops=8, return_all_outputs=True).loop_outputs) == 8


def test_bptt_and_loop_range_validation_errors() -> None:
    """Invalid bptt_steps and train_loop_range raise ValueError."""
    p, c, o = nn.Identity(), nn.Identity(), nn.Identity()
    with pytest.raises(ValueError, match="bptt_steps"):
        LoopedBlock(p, c, o, hidden_dim=8, bptt_steps=0)
    with pytest.raises(ValueError, match="train_loop_range"):
        LoopedBlock(p, c, o, hidden_dim=8, train_loop_range=(5, 2))
    with pytest.raises(ValueError, match="train_loop_range"):
        LoopedBlock(p, c, o, hidden_dim=8, train_loop_range=(0, 3))
