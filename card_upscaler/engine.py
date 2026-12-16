"""Download and invoke realesrgan-ncnn-vulkan.

Binaries and weights live in the user cache, never in the repository.
The model directory is named ``models`` on purpose: the official binary
rejects ``-m`` unless that path contains the substring ``models``.
"""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from card_upscaler.models import (
    BINARY_NAMES,
    COMMUNITY_MODEL_IDS,
    OFFICIAL_MODEL_FILES,
    RELEASE_BASE,
    UPSCAYL_RAW,
    engine_zip_name,
    get_model,
)

FAST_TILE = 256
_USER_AGENT = "card-upscaler"
_MIN_BIN_BYTES = 100_000


class UnsupportedPlatform(RuntimeError):
    """No official ncnn binary for this OS and CPU."""


def detect_platform(system: str | None = None, machine: str | None = None) -> str:
    system = sys.platform if system is None else system
    machine = platform.machine() if machine is None else machine
    machine = machine.lower()
    if system == "darwin":
        if machine in {"arm64", "aarch64"}:
            return "macos-arm64"
        if machine in {"x86_64", "amd64"}:
            return "macos-x64"
    elif system == "linux":
        if machine in {"x86_64", "amd64"}:
            return "linux-x64"
    elif system in {"win32", "cygwin"}:
        return "windows"
    raise UnsupportedPlatform(
        f"no realesrgan-ncnn-vulkan build for {system} {machine}. "
        "Supported targets: macos-arm64, macos-x64, linux-x64, windows."
    )


def cache_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
        return root / "card_upscaler" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "card_upscaler"
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "card_upscaler"


def models_dir() -> Path:
    return cache_dir() / "models"


def engine_dir() -> Path:
    return cache_dir() / "bin"


def engine_filename() -> str:
    if sys.platform == "win32":
        return "realesrgan-ncnn-vulkan.exe"
    return "realesrgan-ncnn-vulkan"


def engine_path() -> Path:
    return engine_dir() / engine_filename()


def tile_size(width: int, height: int, quality: str) -> int:
    """Tile passed to ``-t``.

    ``max`` covers the whole image: the binary's default of 0 caps the tile
    at 200 px, which leaves seams on a card. ``fast`` is an explicit 256 px
    tile and does not change the model.
    """
    if quality == "fast":
        return FAST_TILE
    if quality != "max":
        raise ValueError(f"unknown quality {quality!r}; use max or fast")
    longest = max(int(width), int(height), 32)
    return ((longest + 31) // 32) * 32


def ensure_installed() -> list[str]:
    """Download any missing engine or model files. Returns names written."""
    cache_dir().mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir() / ".install.lock"
    # msvcrt.locking needs a byte to exist in the file.
    if not lock_path.is_file() or lock_path.stat().st_size == 0:
        lock_path.write_bytes(b"\0")
    with lock_path.open("a+b") as handle:
        _lock(handle)
        try:
            return _ensure_installed()
        finally:
            _unlock(handle)


def run_realesrgan(
    source: Path,
    dest: Path,
    *,
    model_id: str,
    tile: int,
    tta: bool,
) -> None:
    """Run one image through the cached ncnn binary."""
    ensure_installed()
    spec = get_model(model_id)
    command = [
        str(engine_path()),
        "-i",
        str(source),
        "-o",
        str(dest),
        "-n",
        spec.ncnn_name,
        "-s",
        str(spec.scale),
        "-m",
        str(models_dir()),
        "-t",
        str(tile),
        "-f",
        "png",
    ]
    if tta:
        command.append("-x")
    kwargs: dict = {"capture_output": True, "text": True, "check": False}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    completed = subprocess.run(command, **kwargs)
    if completed.returncode != 0 or not Path(dest).is_file():
        detail = (completed.stderr or completed.stdout or "").strip()
        if len(detail) > 2000:
            detail = detail[-2000:]
        message = (
            f"realesrgan-ncnn-vulkan exited {completed.returncode} "
            f"for {Path(source).name}"
        )
        if detail:
            message = f"{message}: {detail}"
        raise RuntimeError(message)


def extract_release_zip(zip_path: Path, bin_dir: Path, model_directory: Path) -> list[str]:
    """Pull the binary and official models out of a release zip."""
    written: list[str] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if name in BINARY_NAMES:
                target = bin_dir / name
            elif name in OFFICIAL_MODEL_FILES:
                target = model_directory / name
            else:
                continue
            _write_bytes(target, archive.read(info))
            written.append(name)
    return written


def _ensure_installed() -> list[str]:
    fetched: list[str] = []
    binary_dir = engine_dir()
    weights = models_dir()
    binary_dir.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    executable = engine_path()
    missing_official = [name for name in OFFICIAL_MODEL_FILES if not (weights / name).is_file()]
    if not executable.is_file() or missing_official:
        platform_key = detect_platform()
        zip_name = engine_zip_name(platform_key)
        with tempfile.TemporaryDirectory(prefix="card-upscaler-") as tmp:
            zip_path = Path(tmp) / zip_name
            _download(RELEASE_BASE + zip_name, zip_path)
            fetched.extend(extract_release_zip(zip_path, binary_dir, weights))
        if not executable.is_file():
            raise RuntimeError(
                f"the {zip_name} release did not contain {executable.name}"
            )
        if os.name != "nt":
            executable.chmod(executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    if sys.platform == "win32" and not (binary_dir / "vcomp140.dll").is_file():
        raise RuntimeError(
            "the Windows Real-ESRGAN zip did not contain vcomp140.dll, "
            "which the engine needs beside the executable"
        )
    for model_id in COMMUNITY_MODEL_IDS:
        for extension in (".param", ".bin"):
            filename = model_id + extension
            dest = weights / filename
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            _download(UPSCAYL_RAW + filename, dest)
            _validate_weight(dest)
            fetched.append(filename)
    for name in OFFICIAL_MODEL_FILES:
        _validate_weight(weights / name)
    for model_id in COMMUNITY_MODEL_IDS:
        for extension in (".param", ".bin"):
            _validate_weight(weights / (model_id + extension))
    return fetched


def _validate_weight(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"model file {path.name} is missing from {path.parent}")
    if path.suffix == ".param":
        with path.open("rb") as handle:
            head = handle.read(7)
        if head != b"7767517":
            path.unlink(missing_ok=True)
            raise RuntimeError(f"{path.name} is not an ncnn .param file")
    elif path.suffix == ".bin" and path.stat().st_size < _MIN_BIN_BYTES:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"{path.name} is too small to be model weights")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            with partial.open("wb") as handle:
                shutil.copyfileobj(response, handle)
    except urllib.error.URLError as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"could not download {url}: {exc}") from exc
    partial.replace(dest)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(data)
    partial.replace(path)


def _lock(handle) -> None:
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _unlock(handle) -> None:
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
