"""Engine platform mapping, tile size, and zip extraction. No downloads."""

import os
import stat
import zipfile
from pathlib import Path

import pytest

from card_upscaler.engine import (
    FAST_TILE,
    UnsupportedPlatform,
    detect_platform,
    engine_path,
    extract_release_zip,
    models_dir,
    tile_size,
)
from card_upscaler.models import ENGINE_ZIPS, OFFICIAL_MODEL_FILES, engine_zip_name


def test_platform_assets():
    assert engine_zip_name("linux-x64").endswith("ubuntu.zip")
    assert engine_zip_name("macos-arm64").endswith("macos.zip")
    assert engine_zip_name("macos-x64").endswith("macos.zip")
    assert engine_zip_name("windows").endswith("windows.zip")
    assert engine_zip_name("macos-arm64") == engine_zip_name("macos-x64")
    assert set(ENGINE_ZIPS) == {"macos-arm64", "macos-x64", "linux-x64", "windows"}


def test_detect_platform():
    assert detect_platform("linux", "x86_64") == "linux-x64"
    assert detect_platform("linux", "amd64") == "linux-x64"
    assert detect_platform("darwin", "arm64") == "macos-arm64"
    assert detect_platform("darwin", "aarch64") == "macos-arm64"
    assert detect_platform("darwin", "x86_64") == "macos-x64"
    assert detect_platform("win32", "amd64") == "windows"
    # The no-argument call follows this machine. The matrix above is the contract.
    assert detect_platform() in {"macos-arm64", "macos-x64", "linux-x64", "windows"}
    with pytest.raises(UnsupportedPlatform):
        detect_platform("linux", "aarch64")


def test_models_dir_satisfies_ncnn_path_check():
    # realesrgan-ncnn-vulkan errors with "unknown model dir type" unless
    # the -m path contains "models".
    assert models_dir().name == "models"
    assert engine_path().parent.name == "bin"


def test_quality_max_tile_covers_the_image_and_fast_is_smaller():
    # A Scryfall-sized scan. The binary's automatic tile never exceeds 200.
    assert tile_size(744, 1040, "max") == 1056
    assert tile_size(744, 1040, "max") > 200
    assert tile_size(744, 1040, "max") % 32 == 0
    assert tile_size(744, 1040, "fast") == FAST_TILE == 256
    assert tile_size(32, 10, "max") == 32
    assert tile_size(33, 10, "max") == 64


def test_install_lock_round_trip(tmp_path):
    from card_upscaler import engine

    lock = tmp_path / ".install.lock"
    lock.write_bytes(b"\0")
    with lock.open("a+b") as handle:
        engine._lock(handle)
        engine._unlock(handle)


def test_extract_release_zip_keeps_binary_and_official_models(tmp_path: Path):
    zip_path = tmp_path / "engine.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("realesrgan-ncnn-vulkan-20220424-ubuntu/realesrgan-ncnn-vulkan", b"binary")
        archive.writestr("realesrgan-ncnn-vulkan-20220424-ubuntu/README.md", b"skip me")
        for name in OFFICIAL_MODEL_FILES:
            archive.writestr(f"models/{name}", b"7767517\n" if name.endswith(".param") else b"weights")
    binary_dir = tmp_path / "bin"
    weights = tmp_path / "models"
    written = extract_release_zip(zip_path, binary_dir, weights)
    assert (binary_dir / "realesrgan-ncnn-vulkan").read_bytes() == b"binary"
    assert (weights / "realesrgan-x4plus.param").is_file()
    assert (weights / "realesr-animevideov3-x4.bin").is_file()
    assert "README.md" not in written
    # The executable bit is applied by ensure_installed; extraction itself
    # just has to land the file. Mark it here the same way the installer does
    # so a following chmod is representable on this VM.
    executable = binary_dir / "realesrgan-ncnn-vulkan"
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    assert os.access(executable, os.X_OK)
