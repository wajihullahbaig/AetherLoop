"""Phase 2: Skewed/noisy OCR dataset loaders, character tokenizer, and CER/WER metrics.

Supports:
  - ``SyntheticOCRDataset``: procedural skewed/curved/noisy document-crop & receipt-line
    images with exact ground-truth homography/TPS unwarping flows + text labels.
  - ``EMNISTWordDataset``: composes downloaded open-source EMNIST handwritten characters
    into multi-character warped word crops with exact ground-truth unwarping flows.
  - ``OCRTokenizer``: compact character vocabulary with ``<pad>``, ``<mask>``, ``<bos>``,
    and ``<eos>`` tokens for bidirectional masked-diffusion decoding.
  - ``compute_cer`` / ``compute_wer``: standard edit-distance OCR KPIs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import Dataset

from src.data.synthetic_warps import (
    WarpType,
    sample_homography_flows,
    sample_tps_flows,
)

# Compact alphanumeric + receipt/document punctuation charset.
DEFAULT_CHARSET: str = (
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -.,/:$"
)

# Balanced EMNIST class index -> ASCII character mapping (47 classes).
EMNIST_BALANCED_CHARS: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

_WORD_BANK: tuple[str, ...] = (
    "AETHER", "LOOP", "VISION", "AUDIO", "TOTAL", "SUBTOTAL", "TAX", "DATE",
    "INVOICE", "RECEIPT", "ORDER", "ITEM", "PRICE", "QTY", "CASH", "CARD",
    "PAID", "CHANGE", "THANK", "YOU", "STORE", "MARKET", "COFFEE", "BREAD",
    "APPLE", "ORANGE", "PAPER", "PIXEL", "TOKEN", "MODEL", "TRAIN", "EPOCH",
    "VALID", "SCORE", "WARP", "GRID", "TEXT", "LINE", "PAGE", "SCAN",
    "NORTH", "SOUTH", "EAST", "WEST", "ALPHA", "BETA", "GAMMA", "DELTA",
    "PyTorch", "Neural", "Depth", "Signal", "Matrix", "Vector", "Tensor",
)


class OCRTokenizer:
    """Character-level tokenizer with special tokens for masked-diffusion OCR."""

    PAD_ID: int = 0
    MASK_ID: int = 1
    BOS_ID: int = 2
    EOS_ID: int = 3

    def __init__(self, charset: str = DEFAULT_CHARSET) -> None:
        unique_chars: list[str] = []
        seen: set[str] = set()
        for ch in charset:
            if ch not in seen:
                seen.add(ch)
                unique_chars.append(ch)
        self.charset = "".join(unique_chars)
        self.special_tokens: tuple[str, ...] = ("<pad>", "<mask>", "<bos>", "<eos>")
        self._id_to_char: list[str] = list(self.special_tokens) + unique_chars
        self._char_to_id: dict[str, int] = {
            ch: idx for idx, ch in enumerate(self._id_to_char)
        }

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_char)

    def encode(self, text: str, max_len: int) -> torch.Tensor:
        """Encode ``text`` into a fixed-length ``[max_len]`` int64 tensor padded with ``PAD_ID``."""
        if max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}.")
        ids = [self._char_to_id[ch] for ch in text if ch in self._char_to_id]
        ids = ids[:max_len]
        padded = ids + [self.PAD_ID] * (max_len - len(ids))
        return torch.tensor(padded, dtype=torch.long)

    def decode(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        strip_special: bool = True,
    ) -> str:
        """Decode a 1D sequence/tensor of token IDs back into a string."""
        if isinstance(token_ids, torch.Tensor):
            raw_ids = token_ids.detach().cpu().tolist()
        else:
            raw_ids = list(token_ids)

        chars: list[str] = []
        for tid in raw_ids:
            idx = int(tid)
            if idx == self.EOS_ID and strip_special:
                break
            if idx in (self.PAD_ID, self.MASK_ID, self.BOS_ID, self.EOS_ID):
                if not strip_special:
                    chars.append(self._id_to_char[idx])
                continue
            if 0 <= idx < len(self._id_to_char):
                chars.append(self._id_to_char[idx])
        return "".join(chars).strip()


def _levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    curr = [0] * (len_b + 1)
    for i in range(1, len_a + 1):
        curr[0] = i
        a_item = seq_a[i - 1]
        for j in range(1, len_b + 1):
            cost = 0 if a_item == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[len_b]


def compute_cer(predictions: Sequence[str], targets: Sequence[str]) -> float:
    """Compute Character Error Rate (CER = total char edits / total target chars)."""
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length.")
    total_edits = 0
    total_chars = 0
    for pred, tgt in zip(predictions, targets):
        total_edits += _levenshtein_distance(pred, tgt)
        total_chars += len(tgt)
    if total_chars == 0:
        return 0.0 if total_edits == 0 else 1.0
    return float(total_edits) / float(total_chars)


def compute_wer(predictions: Sequence[str], targets: Sequence[str]) -> float:
    """Compute Word Error Rate (WER = total word edits / total target words)."""
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length.")
    total_edits = 0
    total_words = 0
    for pred, tgt in zip(predictions, targets):
        pred_words = pred.split()
        tgt_words = tgt.split()
        total_edits += _levenshtein_distance(pred_words, tgt_words)
        total_words += len(tgt_words)
    if total_words == 0:
        return 0.0 if total_edits == 0 else 1.0
    return float(total_edits) / float(total_words)


def _discover_fonts(font_size: int) -> list[ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """Load available clean TrueType fonts across Windows/Linux, falling back to Pillow default."""
    candidate_paths = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/cour.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ]
    loaded: list[ImageFont.FreeTypeFont | ImageFont.ImageFont] = []
    for path in candidate_paths:
        if path.is_file():
            try:
                loaded.append(ImageFont.truetype(str(path), size=font_size))
            except OSError:
                continue
    if not loaded:
        loaded.append(ImageFont.load_default())
    return loaded


def _sample_receipt_or_word_text(rng: torch.Generator, max_len: int) -> str:
    """Sample a realistic document/receipt word or short line fitting within ``max_len``."""
    mode = int(torch.randint(0, 3, (1,), generator=rng).item())
    if mode == 0:
        # Single or double word
        w1 = _WORD_BANK[int(torch.randint(0, len(_WORD_BANK), (1,), generator=rng).item())]
        if max_len >= len(w1) + 5 and int(torch.randint(0, 2, (1,), generator=rng).item()) == 1:
            w2 = _WORD_BANK[int(torch.randint(0, len(_WORD_BANK), (1,), generator=rng).item())]
            candidate = f"{w1} {w2}"
        else:
            candidate = w1
    elif mode == 1:
        # Receipt price / ID line (e.g. "TOTAL $14.50" or "INV-4821")
        prefix = _WORD_BANK[int(torch.randint(0, 12, (1,), generator=rng).item())]
        dollars = int(torch.randint(1, 99, (1,), generator=rng).item())
        cents = int(torch.randint(0, 100, (1,), generator=rng).item())
        candidate = f"{prefix} ${dollars}.{cents:02d}"
    else:
        # Alphanumeric code (e.g. "A7K-2049")
        letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        code_a = "".join(
            letters[int(torch.randint(0, len(letters), (1,), generator=rng).item())]
            for _ in range(3)
        )
        num_b = int(torch.randint(100, 9999, (1,), generator=rng).item())
        candidate = f"{code_a}-{num_b}"

    return candidate[:max_len].strip()


def _render_text_crop(
    text: str,
    height: int,
    width: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    rng: torch.Generator,
    in_channels: int = 3,
) -> torch.Tensor:
    """Render a clean canonical document/receipt text crop ``[C, H, W]`` in ``[0, 1]``."""
    # Paper-like light background with subtle tint
    bg_base = int(torch.randint(215, 250, (1,), generator=rng).item())
    bg_rgb = (
        max(0, min(255, bg_base + int(torch.randint(-8, 9, (1,), generator=rng).item()))),
        max(0, min(255, bg_base + int(torch.randint(-8, 9, (1,), generator=rng).item()))),
        max(0, min(255, bg_base + int(torch.randint(-12, 6, (1,), generator=rng).item()))),
    )
    ink_val = int(torch.randint(10, 65, (1,), generator=rng).item())
    ink_rgb = (ink_val, ink_val, min(255, ink_val + int(torch.randint(0, 20, (1,), generator=rng).item())))

    canvas = Image.new("RGB", (width, height), color=bg_rgb)
    draw = ImageDraw.Draw(canvas)

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])
    x_pos = max(4, (width - text_w) // 2 - bbox[0])
    y_pos = max(2, (height - text_h) // 2 - bbox[1])

    draw.text((x_pos, y_pos), text, fill=ink_rgb, font=font)

    arr = np.asarray(canvas, dtype=np.float32) / 255.0  # [H, W, 3]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    if in_channels == 1:
        tensor = 0.2989 * tensor[0:1] + 0.5870 * tensor[1:2] + 0.1140 * tensor[2:3]
    return tensor.clamp(0.0, 1.0)


class SyntheticOCRDataset(Dataset[dict[str, Any]]):
    """Skewed, curved, and degraded document/receipt-line OCR dataset with exact GT warps.

    Each item contains:
      - ``warped_image``: ``[C, H, W]`` skewed/degraded input crop in ``[0, 1]``
      - ``clean_image``:  ``[C, H, W]`` canonical straight target crop in ``[0, 1]``
      - ``gt_flow``:      ``[2, H, W]`` exact normalized unwarping displacement field
      - ``tokens``:       ``[max_text_len]`` int64 target token IDs
      - ``text_length``:  scalar int64 length of non-padding tokens
      - ``text``:         ground-truth string
    """

    def __init__(
        self,
        num_samples: int = 3000,
        image_height: int = 32,
        image_width: int = 128,
        in_channels: int = 3,
        max_text_len: int = 16,
        warp_type: WarpType = "both",
        max_displacement: float = 0.18,
        noise_std: float = 0.03,
        blur_prob: float = 0.25,
        seed: int = 42,
        tokenizer: OCRTokenizer | None = None,
        cache_in_memory: bool = False,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        self.num_samples = int(num_samples)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.in_channels = int(in_channels)
        self.max_text_len = int(max_text_len)
        self.warp_type: WarpType = warp_type
        self.max_displacement = float(max_displacement)
        self.noise_std = float(noise_std)
        self.blur_prob = float(blur_prob)
        self.seed = int(seed)
        self.tokenizer = tokenizer or OCRTokenizer()

        font_size = max(12, int(round(self.image_height * 0.56)))
        self._fonts = _discover_fonts(font_size=font_size)

        self._cache: list[dict[str, Any]] | None = None
        if cache_in_memory:
            self._cache = [self._generate_item(idx) for idx in range(self.num_samples)]

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        split: Literal["train", "val"] = "train",
        tokenizer: OCRTokenizer | None = None,
    ) -> SyntheticOCRDataset:
        """Instantiate train or val ``SyntheticOCRDataset`` from a resolved YAML config."""
        d_cfg = config.get("dataset", {})
        m_cfg = config.get("model", {})
        base_seed = int(config.get("reproducibility", {}).get("seed", 42))
        split_seed = base_seed if split == "train" else base_seed + 100_000
        num_samples = int(
            d_cfg.get("train_samples", 3000)
            if split == "train"
            else d_cfg.get("val_samples", 400)
        )
        return cls(
            num_samples=num_samples,
            image_height=int(d_cfg.get("image_height", 32)),
            image_width=int(d_cfg.get("image_width", 128)),
            in_channels=int(m_cfg.get("in_channels", 3)),
            max_text_len=int(d_cfg.get("max_text_len", 16)),
            warp_type=d_cfg.get("warp_type", "both"),
            max_displacement=float(d_cfg.get("max_displacement", 0.18)),
            noise_std=float(d_cfg.get("noise_std", 0.03)),
            blur_prob=float(d_cfg.get("blur_prob", 0.25)),
            seed=split_seed,
            tokenizer=tokenizer,
            cache_in_memory=bool(d_cfg.get("cache_in_memory", False)),
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self.num_samples:
            raise IndexError(f"Index {index} out of range for dataset of size {self.num_samples}.")
        if self._cache is not None:
            return self._cache[index]
        return self._generate_item(index)

    def _generate_item(self, index: int) -> dict[str, Any]:
        rng = torch.Generator()
        rng.manual_seed(self.seed + index * 10007)

        text = _sample_receipt_or_word_text(rng, max_len=self.max_text_len)
        font = self._fonts[int(torch.randint(0, len(self._fonts), (1,), generator=rng).item())]

        clean_img = _render_text_crop(
            text=text,
            height=self.image_height,
            width=self.image_width,
            font=font,
            rng=rng,
            in_channels=self.in_channels,
        )

        if self.warp_type == "both":
            use_homography = bool(torch.randint(0, 2, (1,), generator=rng).item() == 0)
        else:
            use_homography = self.warp_type == "homography"

        if use_homography:
            fwd_grid, gt_flow = sample_homography_flows(
                height=self.image_height,
                width=self.image_width,
                max_corner_offset=self.max_displacement,
                rng=rng,
            )
        else:
            fwd_grid, gt_flow = sample_tps_flows(
                height=self.image_height,
                width=self.image_width,
                max_displacement=self.max_displacement,
                rng=rng,
            )

        warped_img = F.grid_sample(
            clean_img.unsqueeze(0),
            fwd_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0)

        # Optional smudge / Gaussian blur degradation
        if self.blur_prob > 0.0 and float(torch.rand(1, generator=rng).item()) < self.blur_prob:
            pil_in = Image.fromarray(
                (warped_img.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                if warped_img.shape[0] == 3
                else (warped_img[0].numpy() * 255.0).clip(0, 255).astype(np.uint8)
            )
            blurred = pil_in.filter(ImageFilter.GaussianBlur(radius=0.8))
            arr = np.asarray(blurred, dtype=np.float32) / 255.0
            warped_img = (
                torch.from_numpy(arr).permute(2, 0, 1).contiguous()
                if arr.ndim == 3
                else torch.from_numpy(arr).unsqueeze(0).contiguous()
            )

        if self.noise_std > 0.0:
            noise = torch.randn(warped_img.shape, generator=rng) * self.noise_std
            warped_img = (warped_img + noise).clamp(0.0, 1.0)

        tokens = self.tokenizer.encode(text, max_len=self.max_text_len)
        text_length = torch.tensor(len(text), dtype=torch.long)

        return {
            "warped_image": warped_img,
            "clean_image": clean_img,
            "gt_flow": gt_flow,
            "tokens": tokens,
            "text_length": text_length,
            "text": text,
        }


class EMNISTWordDataset(Dataset[dict[str, Any]]):
    """Composes downloaded open-source EMNIST handwritten characters into warped word crops.

    Requires ``data/ocr/emnist/`` (via ``python scripts/download_data.py --dataset emnist``)
    unless an explicit ``base_dataset`` is supplied (for offline unit testing).
    """

    def __init__(
        self,
        data_root: str | Path = "data",
        split: Literal["train", "val"] = "train",
        num_samples: int = 2000,
        image_height: int = 32,
        image_width: int = 128,
        in_channels: int = 3,
        min_word_len: int = 3,
        max_word_len: int = 7,
        max_text_len: int = 16,
        warp_type: WarpType = "both",
        max_displacement: float = 0.16,
        noise_std: float = 0.02,
        seed: int = 42,
        tokenizer: OCRTokenizer | None = None,
        base_dataset: Dataset[Any] | None = None,
    ) -> None:
        self.num_samples = int(num_samples)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.in_channels = int(in_channels)
        self.min_word_len = int(min_word_len)
        self.max_word_len = min(int(max_word_len), int(max_text_len))
        self.max_text_len = int(max_text_len)
        self.warp_type: WarpType = warp_type
        self.max_displacement = float(max_displacement)
        self.noise_std = float(noise_std)
        self.seed = int(seed)
        self.tokenizer = tokenizer or OCRTokenizer()

        if base_dataset is not None:
            self._base = base_dataset
        else:
            from torchvision import datasets

            emnist_dir = Path(data_root) / "ocr" / "emnist"
            if not emnist_dir.exists():
                raise FileNotFoundError(
                    f"EMNIST not found at {emnist_dir}. "
                    "Download it first with: python scripts/download_data.py --dataset emnist"
                )
            self._base = datasets.EMNIST(
                root=str(emnist_dir),
                split="balanced",
                train=(split == "train"),
                download=False,
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = torch.Generator()
        rng.manual_seed(self.seed + index * 10009)

        word_len = int(
            torch.randint(self.min_word_len, self.max_word_len + 1, (1,), generator=rng).item()
        )
        base_len = len(self._base)  # type: ignore[arg-type]

        glyphs: list[torch.Tensor] = []
        chars: list[str] = []
        for _ in range(word_len):
            char_idx = int(torch.randint(0, base_len, (1,), generator=rng).item())
            raw_img, label = self._base[char_idx]
            if isinstance(raw_img, torch.Tensor):
                g = raw_img.float()
                if g.ndim == 3:
                    g = g.mean(dim=0)
            else:
                # EMNIST images are stored transposed; transpose back to upright orientation.
                arr = np.asarray(raw_img, dtype=np.float32) / 255.0
                g = torch.from_numpy(arr.T.copy())
            # Invert white-on-black EMNIST to dark-ink-on-paper to match document crops.
            glyphs.append((1.0 - g).clamp(0.0, 1.0))
            lbl = int(label)
            chars.append(
                EMNIST_BALANCED_CHARS[lbl] if 0 <= lbl < len(EMNIST_BALANCED_CHARS) else "?"
            )

        text = "".join(chars)
        strip = torch.cat(glyphs, dim=1)  # [h_g, w_total]
        strip_t = strip.unsqueeze(0).unsqueeze(0)  # [1, 1, h_g, w_total]
        target_w = min(self.image_width - 8, max(16, word_len * int(self.image_height * 0.72)))
        target_h = self.image_height - 4
        resized = F.interpolate(
            strip_t, size=(target_h, target_w), mode="bilinear", align_corners=False
        ).squeeze(0)  # [1, target_h, target_w]

        clean_gray = torch.full((1, self.image_height, self.image_width), 0.94, dtype=torch.float32)
        x0 = (self.image_width - target_w) // 2
        y0 = (self.image_height - target_h) // 2
        clean_gray[:, y0 : y0 + target_h, x0 : x0 + target_w] = resized

        clean_img = clean_gray.repeat(self.in_channels, 1, 1)

        if self.warp_type == "both":
            use_homography = bool(torch.randint(0, 2, (1,), generator=rng).item() == 0)
        else:
            use_homography = self.warp_type == "homography"

        if use_homography:
            fwd_grid, gt_flow = sample_homography_flows(
                height=self.image_height,
                width=self.image_width,
                max_corner_offset=self.max_displacement,
                rng=rng,
            )
        else:
            fwd_grid, gt_flow = sample_tps_flows(
                height=self.image_height,
                width=self.image_width,
                max_displacement=self.max_displacement,
                rng=rng,
            )

        warped_img = F.grid_sample(
            clean_img.unsqueeze(0),
            fwd_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0)

        if self.noise_std > 0.0:
            warped_img = (warped_img + torch.randn(warped_img.shape, generator=rng) * self.noise_std).clamp(
                0.0, 1.0
            )

        tokens = self.tokenizer.encode(text, max_len=self.max_text_len)
        return {
            "warped_image": warped_img,
            "clean_image": clean_img,
            "gt_flow": gt_flow,
            "tokens": tokens,
            "text_length": torch.tensor(len(text), dtype=torch.long),
            "text": text,
        }
