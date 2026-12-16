"""Pipeline: filenames, fit, DPI, and a mocked ncnn subprocess."""

import struct
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from card_upscaler.engine import tile_size
from card_upscaler.models import ANIMEVIDEO_V3, ULTRASHARP_4X
from card_upscaler.upscale import (
    CARD_HEIGHT_PX,
    CARD_WIDTH_PX,
    fit_to_card,
    orient_portrait,
    output_filename,
    should_skip_model,
    upscale_folder,
)


def test_skip_only_when_lossless_and_already_large_enough():
    assert should_skip_model(".png", CARD_WIDTH_PX, CARD_HEIGHT_PX)
    assert should_skip_model(".tiff", 3000, 4200)
    assert should_skip_model(".bmp", CARD_WIDTH_PX, CARD_HEIGHT_PX)
    assert not should_skip_model(".jpg", CARD_WIDTH_PX, CARD_HEIGHT_PX)
    assert not should_skip_model(".jpeg", 4000, 5000)
    assert not should_skip_model(".webp", CARD_WIDTH_PX, CARD_HEIGHT_PX)
    assert not should_skip_model(".jfif", CARD_WIDTH_PX, CARD_HEIGHT_PX)
    assert not should_skip_model(".png", CARD_WIDTH_PX - 1, CARD_HEIGHT_PX)
    assert not should_skip_model(".png", CARD_WIDTH_PX, CARD_HEIGHT_PX - 1)


def test_filenames_keep_the_stem():
    assert output_filename(Path("Lightning Bolt.png")) == "Lightning Bolt.png"
    assert output_filename(Path("card.jpg")) == "card.png"


def test_sideways_card_is_rotated_and_a_banner_is_not():
    sideways = Image.new("RGB", (130, 93), (1, 2, 3))
    turned, rotated = orient_portrait(sideways)
    assert rotated
    assert turned.size == (93, 130)
    banner = Image.new("RGB", (400, 50), (1, 2, 3))
    _same, rotated = orient_portrait(banner)
    assert not rotated


def test_fit_matching_aspect_and_letterbox_without_crop():
    card = Image.new("RGB", (93, 130), (4, 5, 6))
    fitted = fit_to_card(card)
    assert fitted.size == (CARD_WIDTH_PX, CARD_HEIGHT_PX)

    square = Image.new("RGB", (64, 64), (10, 20, 30))
    boxed = fit_to_card(square)
    assert boxed.size == (CARD_WIDTH_PX, CARD_HEIGHT_PX)
    assert boxed.getpixel((0, 0)) == (0, 0, 0)
    assert boxed.getpixel((1488, 2080)) == (10, 20, 30)


def test_mocked_subprocess_writes_dpi_and_uses_a_whole_image_tile(tmp_path, monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        source = Path(command[command.index("-i") + 1])
        dest = Path(command[command.index("-o") + 1])
        with Image.open(source) as image:
            width, height = image.size
        Image.new("RGB", (width * 4, height * 4), (8, 16, 32)).save(dest)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("card_upscaler.engine.ensure_installed", lambda: [])
    monkeypatch.setattr("card_upscaler.engine.subprocess.run", fake_run)

    raw = tmp_path / "in"
    out = tmp_path / "out"
    raw.mkdir()
    # 93×130 is 2976×4160 divided by 32, so the aspect matches a standard card.
    Image.new("RGB", (93, 130), (8, 16, 32)).save(raw / "Bolt.png")

    results = upscale_folder(raw, out, dpi=1200, quality="max", jobs=1)
    assert results[0]["model"] == ULTRASHARP_4X
    assert results[0]["skipped"] is False
    assert (out / "Bolt.png").is_file()

    command = calls[0]
    assert command[command.index("-n") + 1] == ULTRASHARP_4X
    assert command[command.index("-s") + 1] == "4"
    assert command[command.index("-f") + 1] == "png"
    tile = int(command[command.index("-t") + 1])
    assert tile == tile_size(93, 130, "max")
    assert tile >= 130
    assert "models" in command[command.index("-m") + 1]
    assert "-x" not in command

    dest = out / "Bolt.png"
    with Image.open(dest) as image:
        assert image.format == "PNG"
        assert image.size == (CARD_WIDTH_PX, CARD_HEIGHT_PX)
        assert round(image.info["dpi"][0]) == 1200
        assert round(image.info["dpi"][1]) == 1200
    ppm_x, ppm_y, unit = png_phys(dest)
    assert unit == 1
    assert ppm_x == ppm_y
    assert abs(ppm_x * 0.0254 - 1200) < 0.01


def test_fast_keeps_the_model_and_uses_the_small_tile(tmp_path, monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        dest = Path(command[command.index("-o") + 1])
        Image.new("RGB", (8, 8), (1, 1, 1)).save(dest)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("card_upscaler.engine.ensure_installed", lambda: [])
    monkeypatch.setattr("card_upscaler.engine.subprocess.run", fake_run)
    raw = tmp_path / "in"
    raw.mkdir()
    Image.new("RGB", (93, 130), (1, 1, 1)).save(raw / "Card.png")
    results = upscale_folder(raw, tmp_path / "out", quality="fast", passes=2, jobs=1)
    command = calls[0]
    assert results[0]["model"] == ULTRASHARP_4X
    assert int(command[command.index("-t") + 1]) == tile_size(93, 130, "fast")
    assert command[-1] == "-x"


def test_print_sized_png_skips_the_engine_and_still_embeds_dpi(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("engine should not run or download")

    monkeypatch.setattr("card_upscaler.engine.ensure_installed", fail)
    monkeypatch.setattr("card_upscaler.engine.subprocess.run", fail)
    raw = tmp_path / "in"
    raw.mkdir()
    Image.new("RGB", (CARD_WIDTH_PX, CARD_HEIGHT_PX), (9, 9, 9)).save(raw / "Ready.png")
    results = upscale_folder(raw, tmp_path / "out", jobs=1)
    assert results[0]["skipped"] is True
    dest = tmp_path / "out" / "Ready.png"
    with Image.open(dest) as image:
        assert image.size == (CARD_WIDTH_PX, CARD_HEIGHT_PX)
        assert round(image.info["dpi"][0]) == 1200


def test_sideways_print_sized_png_is_turned_upright(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("engine should not run or download")

    monkeypatch.setattr("card_upscaler.engine.ensure_installed", fail)
    monkeypatch.setattr("card_upscaler.engine.subprocess.run", fail)
    raw = tmp_path / "in"
    raw.mkdir()
    Image.new("RGB", (CARD_HEIGHT_PX, CARD_WIDTH_PX), (3, 3, 3)).save(raw / "Battlefield.png")
    results = upscale_folder(raw, tmp_path / "out", jobs=1)
    assert results[0]["skipped"] is True
    with Image.open(tmp_path / "out" / "Battlefield.png") as image:
        assert image.size == (CARD_WIDTH_PX, CARD_HEIGHT_PX)


def test_file_size_boundary_uses_the_real_file(tmp_path, monkeypatch):
    monkeypatch.setattr("card_upscaler.engine.ensure_installed", lambda: [])

    def fake_run(command, **kwargs):
        dest = Path(command[command.index("-o") + 1])
        Image.new("RGB", (16, 16), (1, 1, 1)).save(dest)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("card_upscaler.engine.subprocess.run", fake_run)
    raw = tmp_path / "in"
    raw.mkdir()
    _padded_png(raw / "Under.png", 1_350_000 - 1)
    _padded_png(raw / "Exact.png", 1_350_000)
    results = upscale_folder(raw, tmp_path / "out", jobs=1)
    by_name = {Path(item["output"]).name: item["model"] for item in results}
    assert by_name["Under.png"] == ULTRASHARP_4X
    assert by_name["Exact.png"] == ANIMEVIDEO_V3


def test_output_name_collision_is_rejected(tmp_path):
    raw = tmp_path / "in"
    raw.mkdir()
    Image.new("RGB", (8, 8)).save(raw / "card.png")
    Image.new("RGB", (8, 8)).save(raw / "card.jpg")
    with pytest.raises(ValueError, match="both write"):
        upscale_folder(raw, tmp_path / "out", jobs=1)


def test_hidden_files_are_ignored(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("engine should not run")

    monkeypatch.setattr("card_upscaler.engine.subprocess.run", fail)
    raw = tmp_path / "in"
    raw.mkdir()
    Image.new("RGB", (CARD_WIDTH_PX, CARD_HEIGHT_PX)).save(raw / ".hidden.png")
    assert upscale_folder(raw, tmp_path / "out", jobs=1) == []


def png_phys(path: Path) -> tuple[int, int, int]:
    data = path.read_bytes()
    index = data.find(b"pHYs")
    assert index != -1
    return struct.unpack(">IIB", data[index + 4 : index + 13])


def _padded_png(path: Path, size: int) -> None:
    Image.new("RGB", (8, 8), (2, 2, 2)).save(path)
    current = path.stat().st_size
    if current > size:
        raise RuntimeError(f"png is already {current} bytes")
    with path.open("ab") as handle:
        handle.write(b"\0" * (size - current))
    assert path.stat().st_size == size
