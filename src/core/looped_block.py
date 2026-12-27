"""Modality-agnostic weight-tied Prelude -> Core (x T) -> Coda recurrent engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.core.halting import compute_state_delta_ratio
from src.utils.numerics import assert_finite

InjectionMode = Literal["none", "add", "concat", "gated_add"]
GateMode = Literal["residual", "convex"]


def _normalize_channel_dim(channel_dim: int, ndim: int) -> int:
    """Resolve a possibly negative channel dimension against tensor rank."""
    dim = channel_dim if channel_dim >= 0 else ndim + channel_dim
    if not 0 <= dim < ndim:
        raise ValueError(
            f"channel_dim={channel_dim} is out of range for tensor with ndim={ndim}."
        )
    return dim


def _apply_pointwise_linear(
    linear: nn.Linear,
    tensor: torch.Tensor,
    channel_dim: int,
) -> torch.Tensor:
    """Apply an ``nn.Linear`` along an arbitrary ``channel_dim`` (e.g. -1 or 1).

    Input:  ``[B, ..., C_in, ...]`` (with ``C_in`` at ``channel_dim``)
    Output: ``[B, ..., C_out, ...]`` (with ``C_out`` at ``channel_dim``)
    """
    dim = _normalize_channel_dim(channel_dim, tensor.ndim)
    if dim == tensor.ndim - 1:
        return linear(tensor)
    moved = tensor.movedim(dim, -1)
    projected = linear(moved)
    return projected.movedim(-1, dim)


class GatedResidualUpdate(nn.Module):
    """Self-modulating gated residual update to stabilize multi-depth recurrence.

    Prevents latent amplification or collapse across variable loop counts ``T``
    by computing a bounded element-wise gate ``g in (0, 1)`` from ``[h_prev, delta]``:
    - ``mode="residual"``: ``h_next = h_prev + g * delta``
    - ``mode="convex"``:   ``h_next = (1 - g) * h_prev + g * delta``

    Input:
        h_prev: ``[B, ..., D]`` (if ``channel_dim=-1``) or ``[B, D, H, W]`` (if ``channel_dim=1``)
        delta:  same shape as ``h_prev``
    Output:
        h_next: same shape as ``h_prev``
    """

    def __init__(
        self,
        hidden_dim: int,
        channel_dim: int = -1,
        mode: GateMode = "residual",
        gate_bias_init: float = -1.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if mode not in ("residual", "convex"):
            raise ValueError(f"Unsupported gate mode '{mode}'. Expected 'residual' or 'convex'.")

        self.hidden_dim = hidden_dim
        self.channel_dim = channel_dim
        self.mode: GateMode = mode

        self.gate_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, gate_bias_init)

    def forward(self, h_prev: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        if h_prev.shape != delta.shape:
            raise ValueError(
                f"Shape mismatch in GatedResidualUpdate: h_prev={tuple(h_prev.shape)} "
                f"vs delta={tuple(delta.shape)}."
            )
        dim = _normalize_channel_dim(self.channel_dim, h_prev.ndim)
        combined = torch.cat([h_prev, delta], dim=dim)
        gate = torch.sigmoid(_apply_pointwise_linear(self.gate_proj, combined, dim))
        if self.mode == "convex":
            return (1.0 - gate) * h_prev + gate * delta
        return h_prev + gate * delta


class InputInjector(nn.Module):
    """Re-injects fixed classical priors or prelude anchors into the recurrent state.

    Supports ``"none"``, ``"add"``, ``"concat"``, and ``"gated_add"`` across both
    sequence tensors ``[B, N, D]`` (``channel_dim=-1``) and spatial maps
    ``[B, C, H, W]`` (``channel_dim=1``).

    Input:
        state:  ``[B, ..., hidden_dim, ...]``
        anchor: ``[B, ..., anchor_dim, ...]`` (same non-channel dimensions as ``state``)
    Output:
        fused:  same shape as ``state``
    """

    def __init__(
        self,
        hidden_dim: int,
        anchor_dim: int | None = None,
        channel_dim: int = -1,
        mode: InjectionMode = "add",
        init_scale: float = 0.5,
    ) -> None:
        super().__init__()
        if mode not in ("none", "add", "concat", "gated_add"):
            raise ValueError(
                f"Unsupported injection_mode '{mode}'. "
                "Expected one of 'none', 'add', 'concat', 'gated_add'."
            )
        self.hidden_dim = hidden_dim
        self.anchor_dim = anchor_dim if anchor_dim is not None else hidden_dim
        self.channel_dim = channel_dim
        self.mode: InjectionMode = mode

        self.anchor_proj: nn.Linear | None = None
        self.concat_proj: nn.Linear | None = None
        self.gate_proj: nn.Linear | None = None
        self.scale: nn.Parameter | None = None

        if mode in ("add", "gated_add"):
            if self.anchor_dim != self.hidden_dim:
                self.anchor_proj = nn.Linear(self.anchor_dim, self.hidden_dim)
            if mode == "add":
                self.scale = nn.Parameter(torch.tensor(float(init_scale)))
            else:
                self.gate_proj = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
                nn.init.zeros_(self.gate_proj.weight)
                nn.init.constant_(self.gate_proj.bias, 0.0)
        elif mode == "concat":
            self.concat_proj = nn.Linear(self.hidden_dim + self.anchor_dim, self.hidden_dim)

    def forward(self, state: torch.Tensor, anchor: torch.Tensor | None) -> torch.Tensor:
        if self.mode == "none" or anchor is None:
            return state

        dim = _normalize_channel_dim(self.channel_dim, state.ndim)
        if state.ndim != anchor.ndim:
            raise ValueError(
                f"Rank mismatch between state ({state.ndim}D) and anchor ({anchor.ndim}D)."
            )

        if self.mode == "concat":
            assert self.concat_proj is not None
            fused = torch.cat([state, anchor], dim=dim)
            return _apply_pointwise_linear(self.concat_proj, fused, dim)

        projected_anchor = (
            _apply_pointwise_linear(self.anchor_proj, anchor, dim)
            if self.anchor_proj is not None
            else anchor
        )
        if self.mode == "add":
            assert self.scale is not None
            return state + self.scale * projected_anchor

        # mode == "gated_add"
        assert self.gate_proj is not None
        gate = torch.sigmoid(
            _apply_pointwise_linear(
                self.gate_proj,
                torch.cat([state, projected_anchor], dim=dim),
                dim,
            )
        )
        return state + gate * projected_anchor


@dataclass
class LoopedOutput:
    """Structured output returned by ``LoopedBlock.forward``.

    Attributes:
        final_output: Task output from ``coda(h_T)`` at the final loop depth ``T``.
        loop_outputs: Per-loop outputs ``[coda(h_1), ..., coda(h_T)]`` when
            ``return_all_outputs=True`` (for Deep Supervision), or
            ``[final_output]`` when ``return_all_outputs=False``.
        hidden_states: Intermediate latent states ``[h_1, ..., h_T]`` when
            ``return_hidden_states=True``, otherwise an empty list.
    """

    final_output: torch.Tensor
    loop_outputs: list[torch.Tensor]
    hidden_states: list[torch.Tensor]
    steps_executed: int = 0


class LoopedBlock(nn.Module):
    """Weight-tied ``Prelude -> Core (x T) -> Coda`` container with input injection.

    At each recurrent step ``t in {1, ..., T}``:
      1. Resolves the step anchor (explicit ``anchor``, dynamic ``anchor_fn(h, t)``,
         or prelude state ``h_0`` when ``inject_prelude=True``).
      2. Injects the anchor into the current latent state ``h_{t-1}``.
      3. Applies the shared weight-tied ``core`` module to produce a candidate update.
      4. Applies ``GatedResidualUpdate`` to form ``h_t``.
      5. Optionally evaluates ``coda(h_t)`` for Deep Supervision.

    Input:
        x:      Modality input tensor accepted by ``prelude`` (e.g. ``[B, N, D]`` or ``[B, C, H, W]``)
        anchor: Optional external classical prior tensor re-injected at every loop step
    Output:
        ``LoopedOutput`` containing ``final_output``, ``loop_outputs``, and optional ``hidden_states``
    """

    def __init__(
        self,
        prelude: nn.Module,
        core: nn.Module,
        coda: nn.Module,
        hidden_dim: int,
        default_num_loops: int = 4,
        channel_dim: int = -1,
        anchor_dim: int | None = None,
        injection_mode: InjectionMode = "add",
        inject_prelude: bool = True,
        gate_mode: GateMode = "residual",
        gate_bias_init: float = -1.0,
        pass_step_index: bool = False,
        gradient_checkpointing: bool = False,
        check_finite: bool = False,
        bptt_steps: int | None = None,
        train_loop_range: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        if default_num_loops < 1:
            raise ValueError(f"default_num_loops must be >= 1, got {default_num_loops}.")
        if bptt_steps is not None and int(bptt_steps) < 1:
            raise ValueError(f"bptt_steps must be >= 1 or None, got {bptt_steps}.")
        if train_loop_range is not None:
            lo, hi = int(train_loop_range[0]), int(train_loop_range[1])
            if lo < 1 or hi < lo:
                raise ValueError(
                    f"train_loop_range must satisfy 1 <= lo <= hi, got {train_loop_range}."
                )
            train_loop_range = (lo, hi)

        self.prelude = prelude
        self.core = core
        self.coda = coda
        self.hidden_dim = hidden_dim
        self.default_num_loops = default_num_loops
        self.channel_dim = channel_dim
        self.inject_prelude = inject_prelude
        self.pass_step_index = pass_step_index
        self.gradient_checkpointing = gradient_checkpointing
        self.check_finite = check_finite
        self.bptt_steps: int | None = None if bptt_steps is None else int(bptt_steps)
        self.train_loop_range: tuple[int, int] | None = train_loop_range

        self.injector = InputInjector(
            hidden_dim=hidden_dim,
            anchor_dim=anchor_dim,
            channel_dim=channel_dim,
            mode=injection_mode,
        )
        self.updater = GatedResidualUpdate(
            hidden_dim=hidden_dim,
            channel_dim=channel_dim,
            mode=gate_mode,
            gate_bias_init=gate_bias_init,
        )

    def _run_core_step(
        self,
        h_prev: torch.Tensor,
        step_anchor: torch.Tensor | None,
        step_idx: int,
        core_kwargs: Mapping[str, Any],
    ) -> torch.Tensor:
        """Execute one weight-tied injection -> core -> gated residual step."""
        core_in = self.injector(h_prev, step_anchor)
        if self.pass_step_index:
            delta = self.core(core_in, step_idx=step_idx, **core_kwargs)
        elif core_kwargs:
            delta = self.core(core_in, **core_kwargs)
        else:
            delta = self.core(core_in)
        return self.updater(h_prev, delta)

    def forward(
        self,
        x: torch.Tensor,
        *,
        num_loops: int | None = None,
        bptt_steps: int | None = None,
        halt_threshold: float | None = None,
        min_loops: int = 1,
        anchor: torch.Tensor | None = None,
        anchor_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        return_all_outputs: bool = False,
        return_hidden_states: bool = False,
        core_kwargs: Mapping[str, Any] | None = None,
    ) -> LoopedOutput:
        """Run ``Prelude -> Core (x T) -> Coda``.

        Supports:
          - **Randomized training loop depth** via ``train_loop_range=(lo, hi)``
            when ``self.training`` and ``num_loops is None``.
          - **Truncated BPTT** via ``bptt_steps=k``: runs the first ``T - k`` steps
            under ``torch.no_grad()`` and backpropagates only through the final ``k``
            steps (keeping activation VRAM constant ``O(k)`` while still updating
            ``prelude`` via ``h_0`` re-injection).

        Args:
            x: Input tensor passed to ``prelude``.
            num_loops: Number of recurrent passes ``T`` (defaults to ``default_num_loops``
                or a uniform sample from ``train_loop_range`` during training).
            bptt_steps: Optional override for the truncated BPTT window ``k``.
            anchor: Optional static classical prior tensor injected at every step.
            anchor_fn: Optional callable ``(h_prev, step_idx) -> anchor_tensor`` for
                dynamic re-sampling (e.g. differentiable grid warping in Phase 1/2).
                Mutually exclusive with ``anchor``.
            return_all_outputs: If True, runs ``coda(h_t)`` at every step ``t=1..T``
                for Deep Supervision. If False, runs ``coda`` only once on ``h_T``.
            return_hidden_states: If True, collects ``[h_1, ..., h_T]``.
            core_kwargs: Optional extra keyword arguments forwarded to ``core``.

        Returns:
            ``LoopedOutput`` with final prediction and requested intermediate states.
        """
        if anchor is not None and anchor_fn is not None:
            raise ValueError("Specify at most one of 'anchor' or 'anchor_fn', not both.")

        if num_loops is not None:
            steps = int(num_loops)
        elif self.training and self.train_loop_range is not None:
            lo, hi = self.train_loop_range
            steps = int(torch.randint(lo, hi + 1, (1,)).item())
        else:
            steps = self.default_num_loops
        if steps < 1:
            raise ValueError(f"num_loops must be >= 1, got {steps}.")

        eff_bptt = self.bptt_steps if bptt_steps is None else int(bptt_steps)
        if eff_bptt is not None and eff_bptt < 1:
            raise ValueError(f"bptt_steps must be >= 1 or None, got {eff_bptt}.")
        use_truncated_bptt = (
            self.training
            and torch.is_grad_enabled()
            and eff_bptt is not None
            and 0 < eff_bptt < steps
        )
        grad_start_step = (steps - eff_bptt + 1) if use_truncated_bptt else 1

        extra_kwargs: Mapping[str, Any] = core_kwargs or {}
        h_0: torch.Tensor = self.prelude(x)
        if self.check_finite:
            assert_finite(h_0, name="prelude_state_h0")
        h = h_0

        loop_outputs: list[torch.Tensor] = []
        hidden_states: list[torch.Tensor] = []

        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        use_halting = (not self.training) and (halt_threshold is not None)
        min_halt_step = max(1, int(min_loops))
        executed = 0

        for step_idx in range(1, steps + 1):
            executed = step_idx
            h_before = h if use_halting else None
            in_no_grad = use_truncated_bptt and step_idx < grad_start_step
            if use_truncated_bptt and step_idx == grad_start_step:
                # Detach recurrent boundary so backward stops strictly at k steps,
                # and clear AMP autocast weight cache so casts created inside the
                # no_grad prefix (requires_grad=False) are never reused in grad steps!
                h = h.detach()
                torch.clear_autocast_cache()

            if in_no_grad:
                with torch.no_grad():
                    if anchor_fn is not None:
                        step_anchor: torch.Tensor | None = anchor_fn(h, step_idx)
                    elif anchor is not None:
                        step_anchor = anchor
                    elif self.inject_prelude:
                        step_anchor = h_0
                    else:
                        step_anchor = None

                    h = self._run_core_step(h, step_anchor, step_idx, extra_kwargs)
                    if self.check_finite:
                        assert_finite(h, name=f"loop_state_t{step_idx}")
                    if return_hidden_states:
                        hidden_states.append(h)
                    if return_all_outputs:
                        step_out = self.coda(h)
                        if self.check_finite:
                            assert_finite(step_out, name=f"loop_output_t{step_idx}")
                        loop_outputs.append(step_out)
                continue

            if anchor_fn is not None:
                step_anchor = anchor_fn(h, step_idx)
            elif anchor is not None:
                step_anchor = anchor
            elif self.inject_prelude:
                step_anchor = h_0
            else:
                step_anchor = None

            if use_ckpt:
                # Checkpoint only when tensors require gradients or parameters do.
                def _step_fn(
                    state_in: torch.Tensor,
                    anc_in: torch.Tensor | None,
                    _idx: int = step_idx,
                ) -> torch.Tensor:
                    return self._run_core_step(state_in, anc_in, _idx, extra_kwargs)

                if step_anchor is None:
                    h = grad_checkpoint(
                        lambda s, _idx=step_idx: self._run_core_step(s, None, _idx, extra_kwargs),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h = grad_checkpoint(_step_fn, h, step_anchor, use_reentrant=False)
            else:
                h = self._run_core_step(h, step_anchor, step_idx, extra_kwargs)

            if self.check_finite:
                assert_finite(h, name=f"loop_state_t{step_idx}")

            if return_hidden_states:
                hidden_states.append(h)
            if return_all_outputs:
                step_out = self.coda(h)
                if self.check_finite:
                    assert_finite(step_out, name=f"loop_output_t{step_idx}")
                loop_outputs.append(step_out)

            if use_halting and step_idx >= min_halt_step and h_before is not None:
                rel_delta = float(compute_state_delta_ratio(h_before, h).mean().item())
                if rel_delta < float(halt_threshold):  # type: ignore[arg-type]
                    break

        if return_all_outputs:
            final_output = loop_outputs[-1]
        else:
            final_output = self.coda(h)
            if self.check_finite:
                assert_finite(final_output, name="final_output")
            loop_outputs = [final_output]

        return LoopedOutput(
            final_output=final_output,
            loop_outputs=loop_outputs,
            hidden_states=hidden_states,
            steps_executed=executed,
        )
