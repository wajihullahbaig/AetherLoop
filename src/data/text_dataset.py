"""Phase 6: Compact character-level text datasets for unified multi-modal AetherLoop.

Supports:
  - Open-source ``tiny_shakespeare`` (~1.1 MB plain text under ``data/text/tiny_shakespeare/``)
  - Built-in compact public-domain fallback corpus (offline unit tests & zero-network smoke runs)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset

# Short public-domain excerpt used strictly as an offline fallback for tests/smoke runs.
_BUILTIN_FALLBACK_TEXT: str = (
    "First Citizen:\n"
    "Before we proceed any further, hear me speak.\n\n"
    "All:\n"
    "Speak, speak.\n\n"
    "First Citizen:\n"
    "You are all resolved rather to die than to famish?\n\n"
    "All:\n"
    "Resolved. resolved.\n\n"
    "First Citizen:\n"
    "First, you know Caius Marcius is chief enemy to the people.\n\n"
    "All:\n"
    "We know't, we know't.\n\n"
    "First Citizen:\n"
    "Let us kill him, and we'll have corn at our own price.\n"
    "Is't a verdict?\n\n"
    "All:\n"
    "No more talking on't; let it be done: away, away!\n\n"
    "Second Citizen:\n"
    "One word, good citizens.\n\n"
    "First Citizen:\n"
    "We are accounted poor citizens, the patricians good.\n"
    "What authority surfeits on would relieve us: if they\n"
    "would yield us but the superfluity, while it were\n"
    "wholesome, we might guess they relieved us humanely.\n"
) * 32


class CharTokenizer:
    """Deterministic character-level tokenizer for Phase 6 unified text generation."""

    def __init__(self, text: str) -> None:
        chars = sorted(set(text))
        self.itos: list[str] = chars
        self.stoi: dict[str, int] = {ch: idx for idx, ch in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> torch.Tensor:
        ids = [self.stoi.get(ch, 0) for ch in text]
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, token_ids: torch.Tensor | list[int]) -> str:
        raw = token_ids.detach().cpu().tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        return "".join(self.itos[int(i)] for i in raw if 0 <= int(i) < len(self.itos))


class CharTextDataset(Dataset[dict[str, torch.Tensor]]):
    """Sliding-window character-level dataset returning ``(input_ids, target_ids)``."""

    def __init__(
        self,
        text: str,
        seq_len: int = 64,
        split: Literal["train", "val"] = "train",
        val_fraction: float = 0.1,
        tokenizer: CharTokenizer | None = None,
        max_samples: int | None = None,
    ) -> None:
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}.")
        self.seq_len = int(seq_len)
        self.tokenizer = tokenizer or CharTokenizer(text)
        encoded = self.tokenizer.encode(text)

        split_idx = max(seq_len + 2, int(len(encoded) * (1.0 - val_fraction)))
        self.data = encoded[:split_idx] if split == "train" else encoded[split_idx:]
        if len(self.data) <= seq_len + 1:
            self.data = encoded  # Guard for tiny synthetic inputs in tests

        self.stride = max(1, seq_len // 2)
        total = max(1, (len(self.data) - self.seq_len - 1) // self.stride)
        self.num_samples = min(total, int(max_samples)) if max_samples is not None else total

    @classmethod
    def from_data_root(
        cls,
        data_root: str | Path = "data",
        seq_len: int = 64,
        split: Literal["train", "val"] = "train",
        tokenizer: CharTokenizer | None = None,
        max_samples: int | None = None,
        allow_fallback: bool = True,
    ) -> tuple[CharTextDataset, str]:
        """Load ``data/text/tiny_shakespeare/input.txt`` or fall back to built-in text."""
        text_file = Path(data_root) / "text" / "tiny_shakespeare" / "input.txt"
        if text_file.is_file():
            raw = text_file.read_text(encoding="utf-8")
            source_name = "tiny_shakespeare"
        elif allow_fallback:
            raw = _BUILTIN_FALLBACK_TEXT
            source_name = "builtin_fallback"
        else:
            raise FileNotFoundError(
                f"tiny_shakespeare not found at {text_file}. "
                "Download it with: python scripts/download_data.py --dataset tiny_shakespeare"
            )
        ds = cls(
            text=raw,
            seq_len=seq_len,
            split=split,
            tokenizer=tokenizer,
            max_samples=max_samples,
        )
        return ds, source_name

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = (index * self.stride) % max(1, len(self.data) - self.seq_len - 1)
        chunk = self.data[start : start + self.seq_len + 1]
        return {
            "input_ids": chunk[:-1],
            "target_ids": chunk[1:],
        }
