"""Open-source dataset downloader for Project AetherLoop (enforces <= 1 GB cap per dataset).

Usage examples:
    python scripts/download_data.py --list
    python scripts/download_data.py --dataset cifar10
    python scripts/download_data.py --dataset mnist --dataset esc50
    python scripts/download_data.py --phase phase3 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_yaml  # noqa: E402

BYTES_PER_MB = 1024 * 1024
DEFAULT_MAX_DATASET_MB = 1024  # Strict 1 GB cap per problem/dataset
_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming chunk

BackendType = Literal["torchvision", "http_zip", "http_tar", "http_raw"]


class DatasetSizeLimitError(RuntimeError):
    """Raised when a dataset exceeds the strict <= 1 GB disk/download budget."""


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata and download configuration for an open-source dataset."""

    name: str
    phase: str
    modality: str
    approx_size_mb: int
    source_url: str
    backend: BackendType
    description: str
    max_size_mb: int = DEFAULT_MAX_DATASET_MB
    sha256: str | None = None
    remove_archive: bool = True


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "mnist": DatasetSpec(
        name="mnist",
        phase="phase1",
        modality="vision",
        approx_size_mb=15,
        source_url="https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html",
        backend="torchvision",
        description="MNIST handwritten digits (28x28 grayscale) for optional Phase 1 warping tests.",
    ),
    "fashion_mnist": DatasetSpec(
        name="fashion_mnist",
        phase="phase1",
        modality="vision",
        approx_size_mb=35,
        source_url="https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html",
        backend="torchvision",
        description="Fashion-MNIST (28x28 grayscale) for optional Phase 1 geometric warping tests.",
    ),
    "emnist": DatasetSpec(
        name="emnist",
        phase="phase2",
        modality="ocr",
        approx_size_mb=560,
        source_url="https://pytorch.org/vision/stable/generated/torchvision.datasets.EMNIST.html",
        backend="torchvision",
        description="EMNIST Balanced split (handwritten letters & digits) for Phase 2 OCR.",
    ),
    "iiit5k": DatasetSpec(
        name="iiit5k",
        phase="phase2",
        modality="ocr",
        approx_size_mb=100,
        source_url="https://cvit.iiit.ac.in/images/Projects/SceneTextUnderstanding/IIIT5K-Word_V3.0.tar.gz",
        backend="http_tar",
        description="IIIT5K-Words cropped scene-text benchmark for Phase 2 Dual-Space OCR.",
    ),
    "cifar10": DatasetSpec(
        name="cifar10",
        phase="phase3",
        modality="image_gen",
        approx_size_mb=170,
        source_url="https://www.cs.toronto.edu/~kriz/cifar.html",
        backend="torchvision",
        description="CIFAR-10 (32x32 RGB) for fast Phase 3 ImageLoop-DiT experiments.",
    ),
    "flowers102": DatasetSpec(
        name="flowers102",
        phase="phase3",
        modality="image_gen",
        approx_size_mb=340,
        source_url="https://www.robots.ox.ac.uk/~vgg/data/flowers/102/",
        backend="torchvision",
        description="Oxford-102 Flowers (resized to 64x64/128x128 RGB) for Phase 3 ImageLoop-DiT.",
    ),
    "esc50": DatasetSpec(
        name="esc50",
        phase="phase4",
        modality="audio",
        approx_size_mb=600,
        source_url="https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip",
        backend="http_zip",
        description="ESC-50 environmental sound clips (2,000 x 5s WAVs) for Phase 4 AudioLoop-DiT.",
    ),
    "tiny_shakespeare": DatasetSpec(
        name="tiny_shakespeare",
        phase="phase6",
        modality="text",
        approx_size_mb=2,
        source_url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        backend="http_raw",
        description="TinyShakespeare plain-text corpus (~1.1 MB) for Phase 6 unified text generation.",
        remove_archive=False,
    ),
}


def compute_directory_size_bytes(path: Path) -> int:
    """Return total size in bytes of all files recursively under ``path``."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def enforce_size_limit(path: Path, max_bytes: int, label: str) -> int:
    """Verify ``path`` does not exceed ``max_bytes`` on disk, returning its size."""
    total_bytes = compute_directory_size_bytes(path)
    if total_bytes > max_bytes:
        raise DatasetSizeLimitError(
            f"Dataset '{label}' at {path} is {total_bytes / BYTES_PER_MB:.1f} MB, "
            f"exceeding the strict limit of {max_bytes / BYTES_PER_MB:.1f} MB."
        )
    return total_bytes


def verify_sha256(file_path: Path, expected_sha256: str) -> str:
    """Compute SHA-256 of ``file_path`` and verify it matches ``expected_sha256``."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected}, got {actual}."
        )
    return actual


def _download_http_with_limit(url: str, dest_file: Path, max_bytes: int) -> Path:
    """Stream an HTTP(S) download to ``dest_file`` while enforcing ``max_bytes``."""
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "AetherLoop-Downloader/0.1"})

    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) > max_bytes:
                raise DatasetSizeLimitError(
                    f"Remote file {url} reports {int(content_length) / BYTES_PER_MB:.1f} MB, "
                    f"exceeding limit of {max_bytes / BYTES_PER_MB:.1f} MB."
                )

            with dest_file.open("wb") as out_handle:
                while chunk := response.read(_CHUNK_SIZE):
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        raise DatasetSizeLimitError(
                            f"Download of {url} exceeded {max_bytes / BYTES_PER_MB:.1f} MB; aborted."
                        )
                    out_handle.write(chunk)
    except Exception:
        if dest_file.exists():
            dest_file.unlink()
        raise

    return dest_file


def _assert_safe_member_path(target_dir: Path, member_name: str) -> None:
    """Prevent Zip/Tar path traversal outside ``target_dir``."""
    resolved_root = target_dir.resolve()
    resolved_target = (target_dir / member_name).resolve()
    if resolved_root not in resolved_target.parents and resolved_target != resolved_root:
        raise ValueError(
            f"Blocked unsafe archive path traversal entry: '{member_name}'."
        )


def safe_extract_zip(archive_path: Path, target_dir: Path) -> None:
    """Safely extract a ``.zip`` archive into ``target_dir``."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.namelist():
            _assert_safe_member_path(target_dir, member)
        zf.extractall(target_dir)


def safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    """Safely extract a ``.tar`` / ``.tar.gz`` archive into ``target_dir``."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            _assert_safe_member_path(target_dir, member.name)
        tf.extractall(target_dir)


def _download_torchvision_dataset(name: str, target_dir: Path) -> None:
    """Download a torchvision dataset into ``target_dir``."""
    try:
        from torchvision import datasets
    except ImportError as exc:
        raise RuntimeError(
            f"Downloading '{name}' requires torchvision. Install it with: pip install torchvision"
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    if name == "mnist":
        datasets.MNIST(root=str(target_dir), train=True, download=True)
        datasets.MNIST(root=str(target_dir), train=False, download=True)
    elif name == "fashion_mnist":
        datasets.FashionMNIST(root=str(target_dir), train=True, download=True)
        datasets.FashionMNIST(root=str(target_dir), train=False, download=True)
    elif name == "emnist":
        datasets.EMNIST(root=str(target_dir), split="balanced", train=True, download=True)
        datasets.EMNIST(root=str(target_dir), split="balanced", train=False, download=True)
    elif name == "cifar10":
        datasets.CIFAR10(root=str(target_dir), train=True, download=True)
        datasets.CIFAR10(root=str(target_dir), train=False, download=True)
    elif name == "flowers102":
        for split in ("train", "val", "test"):
            datasets.Flowers102(root=str(target_dir), split=split, download=True)
    else:
        raise ValueError(f"Unsupported torchvision dataset '{name}'.")


def download_dataset(
    name: str,
    data_root: Path,
    max_size_mb: int = DEFAULT_MAX_DATASET_MB,
    dry_run: bool = False,
) -> Path:
    """Download and size-verify a registered open-source dataset under ``data/<modality>/<name>``.

    Args:
        name: Registered dataset key (see ``DATASET_REGISTRY``).
        data_root: Base data directory (typically ``data/``).
        max_size_mb: Hard upper limit in MB (capped at 1024 MB by default).
        dry_run: If True, prints target path and returns without downloading.

    Returns:
        Target directory containing the dataset.
    """
    key = name.strip().lower()
    if key not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Unknown dataset '{name}'. Available: {available}")

    spec = DATASET_REGISTRY[key]
    effective_max_mb = min(int(max_size_mb), spec.max_size_mb)
    max_bytes = effective_max_mb * BYTES_PER_MB

    if spec.approx_size_mb > effective_max_mb:
        raise DatasetSizeLimitError(
            f"Dataset '{spec.name}' approx size ({spec.approx_size_mb} MB) "
            f"exceeds cap ({effective_max_mb} MB)."
        )

    target_dir = data_root / spec.modality / spec.name
    if dry_run:
        print(
            f"[dry-run] {spec.name} ({spec.phase}/{spec.modality}, ~{spec.approx_size_mb} MB) "
            f"-> {target_dir}"
        )
        return target_dir

    print(
        f"Downloading '{spec.name}' ({spec.phase}/{spec.modality}, ~{spec.approx_size_mb} MB) "
        f"to {target_dir} ..."
    )
    if spec.backend == "torchvision":
        _download_torchvision_dataset(spec.name, target_dir)
    elif spec.backend == "http_raw":
        filename = Path(spec.source_url).name or f"{spec.name}.txt"
        dest_file = target_dir / filename
        _download_http_with_limit(spec.source_url, dest_file, max_bytes=max_bytes)
        if spec.sha256 is not None:
            verify_sha256(dest_file, spec.sha256)
    elif spec.backend in ("http_zip", "http_tar"):
        suffix = ".zip" if spec.backend == "http_zip" else ".tar.gz"
        archive_path = target_dir / f"{spec.name}{suffix}"
        _download_http_with_limit(spec.source_url, archive_path, max_bytes=max_bytes)
        if spec.sha256 is not None:
            verify_sha256(archive_path, spec.sha256)
        if spec.backend == "http_zip":
            safe_extract_zip(archive_path, target_dir)
        else:
            safe_extract_tar(archive_path, target_dir)
        if spec.remove_archive and archive_path.exists():
            archive_path.unlink()
    else:
        raise ValueError(f"Unsupported backend '{spec.backend}'.")

    try:
        actual_bytes = enforce_size_limit(target_dir, max_bytes=max_bytes, label=spec.name)
    except DatasetSizeLimitError:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    print(
        f"Verified '{spec.name}': {actual_bytes / BYTES_PER_MB:.1f} MB "
        f"(limit {effective_max_mb} MB) at {target_dir}"
    )
    return target_dir


def format_dataset_table() -> str:
    """Format a human-readable summary table of all registered datasets."""
    header = f"{'Dataset':<15} {'Phase':<8} {'Modality':<11} {'~Size':<9} {'Backend':<12} Source"
    sep = "-" * len(header)
    rows = [header, sep]
    for spec in DATASET_REGISTRY.values():
        rows.append(
            f"{spec.name:<15} {spec.phase:<8} {spec.modality:<11} "
            f"{spec.approx_size_mb:>4} MB   {spec.backend:<12} {spec.source_url}"
        )
    return "\n".join(rows)


def _load_default_data_settings() -> tuple[Path, int]:
    """Read default ``data.root`` and ``data.max_dataset_size_mb`` from ``configs/base.yaml``."""
    base_cfg_path = REPO_ROOT / "configs" / "base.yaml"
    if not base_cfg_path.is_file():
        return REPO_ROOT / "data", DEFAULT_MAX_DATASET_MB
    cfg = load_yaml(base_cfg_path)
    data_cfg = cfg.get("data", {})
    root = Path(str(data_cfg.get("root", "data")))
    if not root.is_absolute():
        root = REPO_ROOT / root
    max_mb = int(data_cfg.get("max_dataset_size_mb", DEFAULT_MAX_DATASET_MB))
    return root, max_mb


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``scripts/download_data.py``."""
    default_root, default_max_mb = _load_default_data_settings()
    parser = argparse.ArgumentParser(
        description="Download open-source AetherLoop datasets (<= 1 GB cap per dataset)."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all registered open-source datasets and exit.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Dataset name to download (repeatable, e.g. --dataset cifar10 --dataset esc50).",
    )
    parser.add_argument(
        "--phase",
        choices=("phase1", "phase2", "phase3", "phase4", "phase6"),
        help="Download all registered datasets for a given phase.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_root,
        help=f"Root directory for downloaded datasets (default: {default_root}).",
    )
    parser.add_argument(
        "--max-size-mb",
        type=int,
        default=default_max_mb,
        help=f"Strict per-dataset size limit in MB (default: {default_max_mb}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print target paths and sizes without downloading.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list:
        print(format_dataset_table())
        return 0

    selected: list[str] = []
    for raw_item in args.dataset:
        for token in raw_item.split(","):
            cleaned = token.strip()
            if cleaned and cleaned not in selected:
                selected.append(cleaned)

    if args.phase:
        for spec in DATASET_REGISTRY.values():
            if spec.phase == args.phase and spec.name not in selected:
                selected.append(spec.name)

    if not selected:
        parser.print_help()
        return 1

    for name in selected:
        download_dataset(
            name=name,
            data_root=args.data_root,
            max_size_mb=args.max_size_mb,
            dry_run=args.dry_run,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
