"""Unit tests for Milestone 0.6: scripts/download_data.py (registry, size cap, checksums, safe extract)."""

from __future__ import annotations

import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts import download_data


def test_registry_obeys_one_gb_cap() -> None:
    """Every registered dataset has approx_size_mb and max_size_mb <= 1024 MB."""
    assert len(download_data.DATASET_REGISTRY) >= 6
    for name, spec in download_data.DATASET_REGISTRY.items():
        assert spec.name == name
        assert spec.approx_size_mb <= 1024, f"{name} approx size exceeds 1 GB"
        assert spec.max_size_mb <= 1024, f"{name} max size exceeds 1 GB"
        assert spec.phase in ("phase1", "phase2", "phase3", "phase4", "phase6")
        assert spec.modality in ("vision", "ocr", "image_gen", "audio", "text")


def test_enforce_size_limit(tmp_path: Path) -> None:
    """enforce_size_limit passes within budget and raises DatasetSizeLimitError over budget."""
    data_dir = tmp_path / "sample"
    data_dir.mkdir()
    (data_dir / "blob.bin").write_bytes(b"x" * 2048)

    size = download_data.enforce_size_limit(data_dir, max_bytes=4096, label="sample")
    assert size == 2048

    with pytest.raises(download_data.DatasetSizeLimitError, match="exceeding"):
        download_data.enforce_size_limit(data_dir, max_bytes=1024, label="sample")


def test_verify_sha256(tmp_path: Path) -> None:
    """SHA-256 verification succeeds on matching digest and fails on mismatch."""
    payload = b"aetherloop-checksum-test"
    file_path = tmp_path / "archive.bin"
    file_path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()

    assert download_data.verify_sha256(file_path, expected) == expected
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_data.verify_sha256(file_path, "0" * 64)


def test_safe_extract_zip_and_blocks_traversal(tmp_path: Path) -> None:
    """safe_extract_zip extracts valid archives and blocks path-traversal entries."""
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("subdir/hello.txt", "world")

    out_dir = tmp_path / "extracted_zip"
    download_data.safe_extract_zip(good_zip, out_dir)
    assert (out_dir / "subdir" / "hello.txt").read_text(encoding="utf-8") == "world"

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "bad")

    with pytest.raises(ValueError, match="path traversal"):
        download_data.safe_extract_zip(evil_zip, tmp_path / "blocked_zip")


def test_safe_extract_tar_and_blocks_traversal(tmp_path: Path) -> None:
    """safe_extract_tar extracts valid tar.gz archives and blocks path-traversal entries."""
    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        data = b"tar-content"
        info = tarfile.TarInfo(name="nested/file.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    out_dir = tmp_path / "extracted_tar"
    download_data.safe_extract_tar(good_tar, out_dir)
    assert (out_dir / "nested" / "file.txt").read_bytes() == b"tar-content"

    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        data = b"bad"
        info = tarfile.TarInfo(name="../../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    with pytest.raises(ValueError, match="path traversal"):
        download_data.safe_extract_tar(evil_tar, tmp_path / "blocked_tar")


def test_cli_list_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --list and --dry-run execute cleanly without network calls."""
    assert download_data.main(["--list"]) == 0
    list_out = capsys.readouterr().out
    assert "cifar10" in list_out
    assert "esc50" in list_out

    rc = download_data.main(
        ["--dataset", "cifar10", "--data-root", str(tmp_path), "--dry-run"]
    )
    assert rc == 0
    dry_out = capsys.readouterr().out
    assert "[dry-run] cifar10" in dry_out

    with pytest.raises(download_data.DatasetSizeLimitError):
        download_data.download_dataset(
            "esc50", data_root=tmp_path, max_size_mb=100, dry_run=True
        )
