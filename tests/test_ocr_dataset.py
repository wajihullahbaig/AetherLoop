"""Unit tests for Milestone 2.1: OCRTokenizer, CER/WER KPIs, and skewed OCR datasets."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.data import (
    EMNISTWordDataset,
    OCRTokenizer,
    SyntheticOCRDataset,
    compute_cer,
    compute_wer,
)
from src.models import warp_image
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE2_CONFIG = REPO_ROOT / "configs" / "phase2_ocr_dual.yaml"


def test_ocr_tokenizer_roundtrip_and_special_tokens() -> None:
    """Tokenizer encodes/decodes accurately and preserves special PAD/MASK/BOS/EOS IDs."""
    tok = OCRTokenizer()
    assert tok.vocab_size > 60
    assert tok.PAD_ID == 0
    assert tok.MASK_ID == 1

    text = "TOTAL $42.95"
    encoded = tok.encode(text, max_len=16)
    assert encoded.shape == (16,)
    assert encoded.dtype == torch.long
    assert (encoded[len(text) :] == tok.PAD_ID).all()
    assert tok.decode(encoded) == text

    # Masked tokens are stripped cleanly during decoding.
    masked = encoded.clone()
    masked[0] = tok.MASK_ID
    assert tok.decode(masked) == text[1:]


def test_cer_and_wer_metrics() -> None:
    """CER and WER match exact Levenshtein edit-distance expectations."""
    assert compute_cer(["HELLO", "WORLD"], ["HELLO", "WORLD"]) == pytest.approx(0.0)
    assert compute_wer(["TOTAL $10"], ["TOTAL $10"]) == pytest.approx(0.0)

    # 1 char substitution out of 5 chars -> CER = 0.2
    assert compute_cer(["HALLO"], ["HELLO"]) == pytest.approx(0.2)
    # 1 word substitution out of 2 words -> WER = 0.5
    assert compute_wer(["TOTAL $12"], ["TOTAL $10"]) == pytest.approx(0.5)


@pytest.mark.parametrize("warp_type", ["homography", "tps", "both"])
def test_synthetic_ocr_dataset_shapes_and_unwarp_roundtrip(warp_type: str) -> None:
    """SyntheticOCRDataset produces finite crops, valid tokens, and accurate GT unwarping flows."""
    ds = SyntheticOCRDataset(
        num_samples=6,
        image_height=32,
        image_width=128,
        in_channels=3,
        max_text_len=16,
        warp_type=warp_type,  # type: ignore[arg-type]
        max_displacement=0.14,
        noise_std=0.0,
        blur_prob=0.0,
        seed=42,
    )
    sample = ds[0]
    assert sample["warped_image"].shape == (3, 32, 128)
    assert sample["clean_image"].shape == (3, 32, 128)
    assert sample["gt_flow"].shape == (2, 32, 128)
    assert sample["tokens"].shape == (16,)
    assert isinstance(sample["text"], str) and len(sample["text"]) >= 3
    assert ds.tokenizer.decode(sample["tokens"]) == sample["text"]

    recovered = warp_image(
        sample["warped_image"].unsqueeze(0),
        sample["gt_flow"].unsqueeze(0),
    )
    interior_l1 = (
        recovered[:, :, 6:-6, 16:-16]
        - sample["clean_image"].unsqueeze(0)[:, :, 6:-6, 16:-16]
    ).abs().mean().item()
    assert interior_l1 < 0.08


def test_synthetic_ocr_from_config_and_dataloader() -> None:
    """SyntheticOCRDataset loads from phase2_ocr_dual.yaml and batches cleanly."""
    cfg = load_config(
        PHASE2_CONFIG,
        overrides=["dataset.train_samples=12", "dataset.val_samples=4", "dataset.cache_in_memory=false"],
    )
    train_ds = SyntheticOCRDataset.from_config(cfg, split="train")
    val_ds = SyntheticOCRDataset.from_config(cfg, split="val")
    assert len(train_ds) == 12
    assert len(val_ds) == 4
    assert train_ds[0]["text"] != val_ds[0]["text"] or not torch.equal(
        train_ds[0]["gt_flow"], val_ds[0]["gt_flow"]
    )

    loader = DataLoader(train_ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["warped_image"].shape == (4, 3, 32, 128)
    assert batch["tokens"].shape == (4, 16)
    assert len(batch["text"]) == 4


def test_emnist_word_dataset_with_mock_characters() -> None:
    """EMNISTWordDataset composes multi-character handwritten words and exact GT warps."""
    mock_chars = [(torch.rand(28, 28), i % 36) for i in range(36)]
    ds = EMNISTWordDataset(
        num_samples=4,
        image_height=32,
        image_width=128,
        in_channels=3,
        min_word_len=4,
        max_word_len=6,
        max_text_len=16,
        seed=7,
        base_dataset=mock_chars,  # type: ignore[arg-type]
    )
    sample = ds[0]
    assert sample["warped_image"].shape == (3, 32, 128)
    assert sample["gt_flow"].shape == (2, 32, 128)
    assert 4 <= len(sample["text"]) <= 6
    assert ds.tokenizer.decode(sample["tokens"]) == sample["text"]
