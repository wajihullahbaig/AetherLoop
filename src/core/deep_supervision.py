"""Multi-depth Deep Supervision loss wrapper for recurrent-depth models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from src.core.looped_block import LoopedOutput
from src.utils.numerics import assert_finite

WeightSchedule = Literal["uniform", "linear", "exponential", "final_only", "custom"]


def compute_loop_weights(
    num_loops: int,
    schedule: WeightSchedule = "exponential",
    decay: float = 0.8,
    custom_weights: Sequence[float] | None = None,
    normalize: bool = True,
) -> list[float]:
    """Compute per-loop Deep Supervision weights for loop depths ``t = 1..T``.

    Supported schedules:
      - ``"uniform"``:     ``w_t = 1``
      - ``"linear"``:      ``w_t = t``
      - ``"exponential"``: ``w_t = decay ** (T - t)`` (deeper loops weighted higher)
      - ``"final_only"``:  ``w_T = 1`` and ``w_{t<T} = 0`` (useful for ablations)
      - ``"custom"``:      explicit ``custom_weights`` of length ``num_loops``

    Args:
        num_loops: Number of loop outputs ``T >= 1``.
        schedule: Weighting schedule name.
        decay: Geometric decay factor in ``(0, 1]`` for ``"exponential"``.
        custom_weights: Required when ``schedule == "custom"``.
        normalize: If True, divides weights by their sum so total loss magnitude
            is invariant to loop count ``T``.

    Returns:
        List of ``num_loops`` non-negative floats.
    """
    if num_loops < 1:
        raise ValueError(f"num_loops must be >= 1, got {num_loops}.")

    if schedule == "uniform":
        weights = [1.0] * num_loops
    elif schedule == "linear":
        weights = [float(t) for t in range(1, num_loops + 1)]
    elif schedule == "exponential":
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"decay must be in (0, 1], got {decay}.")
        weights = [float(decay ** (num_loops - t)) for t in range(1, num_loops + 1)]
    elif schedule == "final_only":
        weights = [0.0] * (num_loops - 1) + [1.0]
    elif schedule == "custom":
        if custom_weights is None:
            raise ValueError("custom_weights must be provided when schedule='custom'.")
        if len(custom_weights) != num_loops:
            raise ValueError(
                f"Expected {num_loops} custom weights, got {len(custom_weights)}."
            )
        weights = [float(w) for w in custom_weights]
        if any(w < 0.0 for w in weights):
            raise ValueError("All custom weights must be non-negative.")
    else:
        raise ValueError(
            f"Unsupported schedule '{schedule}'. "
            "Expected 'uniform', 'linear', 'exponential', 'final_only', or 'custom'."
        )

    total = sum(weights)
    if total <= 0.0:
        raise ValueError("Sum of Deep Supervision weights must be strictly positive.")
    if normalize:
        weights = [w / total for w in weights]
    return weights


@dataclass
class DeepSupervisionResult:
    """Aggregated Deep Supervision loss and per-loop diagnostics.

    Attributes:
        total_loss: Differentiable scalar tensor ``sum_t w_t * L_t``.
        per_loop_losses: Detached scalar floats keyed as ``loop_loss_t1``, ...,
            ``loop_loss_tT`` (directly compatible with ``MetricsPlotter``).
        weights: Per-loop weights used to aggregate ``total_loss``.
    """

    total_loss: torch.Tensor
    per_loop_losses: dict[str, float]
    weights: list[float]

    def to_log_dict(self, prefix: str = "") -> dict[str, float]:
        """Return a flat dict ready for ``ExperimentLogger.log_metrics``."""
        out: dict[str, float] = {f"{prefix}loss": float(self.total_loss.detach().item())}
        for key, val in self.per_loop_losses.items():
            out[f"{prefix}{key}"] = val
        return out


class DeepSupervisionLoss(nn.Module):
    """Weighted loss aggregator over all intermediate outputs of a ``LoopedBlock``.

    Input:
        loop_outputs: Sequence of ``T`` prediction tensors ``[y_1, ..., y_T]``
            (or a ``LoopedOutput`` container from ``LoopedBlock``).
        target: Ground-truth target passed to ``loss_fn(y_t, target, **loss_kwargs)``.
    Output:
        ``DeepSupervisionResult`` with differentiable ``total_loss`` and detached
        ``per_loop_losses`` dict (``{"loop_loss_t1": ..., ..., "loop_loss_tT": ...}``).
    """

    def __init__(
        self,
        loss_fn: Callable[..., torch.Tensor],
        schedule: WeightSchedule = "exponential",
        decay: float = 0.8,
        custom_weights: Sequence[float] | None = None,
        normalize: bool = True,
        check_finite: bool = True,
    ) -> None:
        super().__init__()
        self.loss_fn = loss_fn
        self.schedule: WeightSchedule = schedule
        self.decay = float(decay)
        self.custom_weights = list(custom_weights) if custom_weights is not None else None
        self.normalize = bool(normalize)
        self.check_finite = bool(check_finite)

    def forward(
        self,
        loop_outputs: Sequence[torch.Tensor] | LoopedOutput,
        target: Any,
        **loss_kwargs: Any,
    ) -> DeepSupervisionResult:
        """Compute weighted Deep Supervision loss across all loop predictions."""
        outputs: Sequence[torch.Tensor] = (
            loop_outputs.loop_outputs
            if isinstance(loop_outputs, LoopedOutput)
            else loop_outputs
        )
        num_loops = len(outputs)
        if num_loops == 0:
            raise ValueError("loop_outputs must contain at least one tensor.")

        weights = compute_loop_weights(
            num_loops=num_loops,
            schedule=self.schedule,
            decay=self.decay,
            custom_weights=self.custom_weights,
            normalize=self.normalize,
        )

        total_loss: torch.Tensor | None = None
        per_loop_losses: dict[str, float] = {}

        for step_idx, (pred, weight) in enumerate(zip(outputs, weights), start=1):
            step_loss = self.loss_fn(pred, target, **loss_kwargs)
            if step_loss.ndim != 0:
                step_loss = step_loss.mean()
            if self.check_finite:
                assert_finite(step_loss, name=f"loop_loss_t{step_idx}")

            per_loop_losses[f"loop_loss_t{step_idx}"] = float(step_loss.detach().item())

            if weight > 0.0:
                weighted_term = step_loss * weight
                total_loss = (
                    weighted_term if total_loss is None else total_loss + weighted_term
                )

        assert total_loss is not None
        if self.check_finite:
            assert_finite(total_loss, name="deep_supervision_total_loss")
        return DeepSupervisionResult(
            total_loss=total_loss,
            per_loop_losses=per_loop_losses,
            weights=weights,
        )
