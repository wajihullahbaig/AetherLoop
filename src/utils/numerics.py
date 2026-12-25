"""Numerical stability guards for detecting and recovering from NaN/Inf during training."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


class NonFiniteError(FloatingPointError):
    """Raised when NaN or Inf values are detected in activations, losses, or gradients."""


@dataclass(frozen=True)
class GradHealth:
    """Summary of gradient finiteness and L2 norms for a single backward pass."""

    is_finite: bool
    total_norm: float
    core_norm: float | None = None
    bad_params: list[str] = field(default_factory=list)


def assert_finite(tensor: torch.Tensor, name: str = "tensor") -> torch.Tensor:
    """Verify every element of ``tensor`` is finite, raising ``NonFiniteError`` otherwise.

    Args:
        tensor: Tensor to inspect.
        name: Human-readable label included in the diagnostic error message.

    Returns:
        The input ``tensor`` unchanged when all elements are finite.
    """
    if not torch.isfinite(tensor).all():
        nan_count = int(torch.isnan(tensor).sum().item())
        inf_count = int(torch.isinf(tensor).sum().item())
        raise NonFiniteError(
            f"Non-finite values detected in '{name}' "
            f"(shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
            f"nan={nan_count}, inf={inf_count})."
        )
    return tensor


def compute_grad_norm(parameters: Iterable[torch.Tensor]) -> float:
    """Compute the global L2 norm of gradients across ``parameters``."""
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    norms = torch.stack([torch.linalg.vector_norm(g.float(), ord=2) for g in grads])
    return float(torch.linalg.vector_norm(norms, ord=2).item())


def check_gradients_finite(model: nn.Module) -> tuple[bool, list[str]]:
    """Inspect all parameter gradients on ``model`` and list any containing NaN/Inf."""
    bad_params: list[str] = []
    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            bad_params.append(name)
    return (len(bad_params) == 0), bad_params


def clip_and_check_gradients(
    model: nn.Module,
    max_norm: float | None = 1.0,
    core_module: nn.Module | None = None,
) -> GradHealth:
    """Check gradient finiteness, compute global/core norms, and clip if finite.

    Does NOT clip when gradients are non-finite so callers can cleanly skip the
    optimizer step without corrupting weights.

    Args:
        model: Model whose parameter gradients were just populated by ``.backward()``.
        max_norm: Maximum global L2 norm for ``clip_grad_norm_`` (``None`` or ``<= 0`` disables).
        core_module: Optional recurrent core submodule whose gradient norm is tracked separately.

    Returns:
        ``GradHealth`` reporting finiteness, pre-clip L2 norms, and any bad parameter names.
    """
    is_finite, bad_params = check_gradients_finite(model)
    core_norm = (
        compute_grad_norm(core_module.parameters()) if core_module is not None else None
    )

    if not is_finite:
        total_norm = compute_grad_norm(model.parameters())
        return GradHealth(
            is_finite=False,
            total_norm=total_norm,
            core_norm=core_norm,
            bad_params=bad_params,
        )

    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return GradHealth(is_finite=True, total_norm=0.0, core_norm=core_norm)

    if max_norm is not None and max_norm > 0.0:
        total_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm).item())
    else:
        total_norm = compute_grad_norm(params)

    return GradHealth(
        is_finite=True,
        total_norm=total_norm,
        core_norm=core_norm,
        bad_params=[],
    )


class NonFiniteGuard:
    """Tracks consecutive non-finite steps and safely skips corrupted optimizer updates.

    Prevents a single transient NaN/Inf batch or mixed-precision overflow from
    poisoning model weights, while aborting with ``NonFiniteError`` if numerical
    instability persists for ``max_consecutive_bad_steps`` consecutive steps.
    """

    def __init__(
        self,
        max_consecutive_bad_steps: int = 5,
        raise_on_exceed: bool = True,
    ) -> None:
        if max_consecutive_bad_steps < 1:
            raise ValueError(
                f"max_consecutive_bad_steps must be >= 1, got {max_consecutive_bad_steps}."
            )
        self.max_consecutive_bad_steps = int(max_consecutive_bad_steps)
        self.raise_on_exceed = bool(raise_on_exceed)
        self.consecutive_bad_steps: int = 0
        self.total_skipped_steps: int = 0

    def _record_bad_step(self, reason: str) -> None:
        self.consecutive_bad_steps += 1
        self.total_skipped_steps += 1
        if (
            self.raise_on_exceed
            and self.consecutive_bad_steps >= self.max_consecutive_bad_steps
        ):
            raise NonFiniteError(
                f"Aborting training after {self.consecutive_bad_steps} consecutive "
                f"non-finite steps (last reason: {reason})."
            )

    def check_loss(self, loss: torch.Tensor, context: str = "loss") -> bool:
        """Return True if ``loss`` is finite; otherwise record a bad step and return False."""
        if torch.isfinite(loss).all():
            return True
        self._record_bad_step(f"non-finite {context}")
        return False

    def step_or_skip(
        self,
        optimizer: torch.optim.Optimizer,
        model: nn.Module,
        max_grad_norm: float | None = 1.0,
        core_module: nn.Module | None = None,
        scaler: Any | None = None,
    ) -> tuple[bool, GradHealth]:
        """Validate gradients, clip if finite, and step optimizer; otherwise skip safely.

        Args:
            optimizer: Active PyTorch optimizer.
            model: Model being optimized.
            max_grad_norm: Optional L2 gradient clipping threshold.
            core_module: Optional recurrent core submodule for separate norm tracking.
            scaler: Optional ``torch.amp.GradScaler`` when training in ``float16``.

        Returns:
            Tuple ``(stepped, grad_health)`` where ``stepped`` is True iff the
            optimizer updated model weights.
        """
        if scaler is not None:
            scaler.unscale_(optimizer)

        health = clip_and_check_gradients(
            model=model,
            max_norm=max_grad_norm,
            core_module=core_module,
        )
        if not health.is_finite:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.update()
            bad_preview = ", ".join(health.bad_params[:5])
            self._record_bad_step(f"non-finite gradients in [{bad_preview}]")
            return False, health

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        self.consecutive_bad_steps = 0
        return True, health
