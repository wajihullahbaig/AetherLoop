"""Shared modality-agnostic recurrent-depth core primitives."""

from src.core.deep_supervision import (
    DeepSupervisionLoss,
    DeepSupervisionResult,
    compute_loop_weights,
)
from src.core.halting import (
    EntropyHaltingGate,
    compute_prediction_entropy,
    compute_state_delta_ratio,
    select_optimal_loop_depth,
)
from src.core.looped_block import (
    GatedResidualUpdate,
    InputInjector,
    LoopedBlock,
    LoopedOutput,
)

__all__ = [
    "DeepSupervisionLoss",
    "DeepSupervisionResult",
    "EntropyHaltingGate",
    "GatedResidualUpdate",
    "InputInjector",
    "LoopedBlock",
    "LoopedOutput",
    "compute_loop_weights",
    "compute_prediction_entropy",
    "compute_state_delta_ratio",
    "select_optimal_loop_depth",
]
