"""Reproducibility, device resolution, and AMP helpers."""

from __future__ import annotations

import contextlib
import os
import random
from contextlib import AbstractContextManager

import numpy as np
import torch


def set_global_seed(
    seed: int,
    deterministic: bool = False,
    benchmark: bool = True,
) -> None:
    """Fix global random seeds across Python, NumPy, and PyTorch.

    Args:
        seed: Non-negative integer seed applied to all RNGs.
        deterministic: If True, enables deterministic cuDNN/PyTorch algorithms
            (overrides ``benchmark`` to False).
        benchmark: Enables cuDNN autotuner when ``deterministic`` is False.
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = benchmark
        torch.use_deterministic_algorithms(False)


def resolve_device(device_spec: str) -> torch.device:
    """Resolve a configuration device specification to a ``torch.device``.

    Args:
        device_spec: One of ``"auto"``, ``"cuda"``, ``"cpu"``, or an explicit
            PyTorch device string such as ``"cuda:0"``.

    Returns:
        Resolved ``torch.device``.
    """
    spec = device_spec.strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested CUDA device '{device_spec}', but CUDA is not available."
        )
    return torch.device(spec)


def resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """Map a precision string to an autocast dtype for the given device.

    Args:
        precision: One of ``"bfloat16"``, ``"float16"``, or ``"float32"``.
        device: Target compute device.

    Returns:
        The ``torch.dtype`` for ``torch.amp.autocast``, or ``None`` for full
        ``float32`` execution.
    """
    normalized = precision.strip().lower()
    if normalized in ("float32", "fp32"):
        return None
    if normalized in ("bfloat16", "bf16"):
        return torch.bfloat16
    if normalized in ("float16", "fp16"):
        if device.type == "cpu":
            # PyTorch CPU autocast does not support float16 universally; fall back safely.
            return torch.bfloat16
        return torch.float16
    raise ValueError(
        f"Unsupported precision '{precision}'. Expected 'bfloat16', 'float16', or 'float32'."
    )


def amp_autocast(device: torch.device, precision: str) -> AbstractContextManager[None]:
    """Return an autocast context manager matching the configured device and precision.

    Args:
        device: Target compute device.
        precision: Precision name from config (``"bfloat16"``, ``"float16"``, ``"float32"``).

    Returns:
        Context manager for mixed precision or a no-op ``nullcontext`` for float32.
    """
    dtype = resolve_amp_dtype(precision, device)
    if dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=dtype)
