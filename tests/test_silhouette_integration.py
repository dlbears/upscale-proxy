"""Output create_pdf.py can consume, when the submodule is checked out.

The test does not download weights or run the ncnn binary. A lossless PNG
that is already 2976×4160 takes the skip path and only gains DPI metadata.
"""

import json
import struct
from pathlib import Path

import pytest
from PIL import Image

from card_upscaler.upscale import CARD_HEIGHT_PX, CARD_WIDTH_PX, upscale_folder

REPO = Path(__file__).resolve().parents[1]
SUBMODULE = REPO / "third_party" / "silhouette-card-maker"
CREATE_PDF = SUBMODULE / "create_pdf.py"

pytestmark = pytest.mark.skipif(
    not CREATE_PDF.is_file(),
    reason="silhouette-card-maker submodule is not checked out; run git submodule update --init",
)


def test_upscaled_png_matches_create_pdf_expectations(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the integration test must not download or run the engine")

    monkeypatch.setattr("card_upscaler.engine.ensure_installed", fail)
    monkeypatch.setattr("card_upscaler.engine.subprocess.run", fail)

    layouts = json.loads((SUBMODULE / "assets" / "layouts.json").read_text(encoding="utf-8"))
    standard = layouts["card_sizes"]["standard"]
    assert standard["width"] == "63mm"
    assert standard["height"] == "88mm"
    # Letter + standard's default layout is version 6 ("letter-standard-v6").
    assert layouts["layouts"]["letter"]["standard"]["default"]["version"] == 6

    utilities = (SUBMODULE / "utilities.py").read_text(encoding="utf-8")
    assert "def get_image_file_paths" in utilities
    assert '"image/png"' in utilities
    create_pdf = CREATE_PDF.read_text(encoding="utf-8")
    assert "front_dir_path" in create_pdf

    raw = tmp_path / "raw"
    output = tmp_path / "upscaled"
    raw.mkdir()
    Image.new("RGB", (CARD_WIDTH_PX, CARD_HEIGHT_PX), (12, 34, 56)).save(raw / "Island.png")

    results = upscale_folder(raw, output, dpi=1200, jobs=1)
    assert len(results) == 1
    assert results[0]["skipped"] is True
    dest = output / "Island.png"
    assert dest.is_file()
    assert dest.name == "Island.png"
    assert dest.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    with Image.open(dest) as image:
        assert image.format == "PNG"
        assert image.size == (2976, 4160)
        assert image.size == (CARD_WIDTH_PX, CARD_HEIGHT_PX)
        dpi = image.info["dpi"]
        assert round(dpi[0]) == 1200
        assert round(dpi[1]) == 1200

    ppm_x, ppm_y, unit = struct.unpack(">IIB", dest.read_bytes().split(b"pHYs", 1)[1][:9])
    assert unit == 1
    assert abs(ppm_x * 0.0254 - 1200) < 0.01
    assert abs(ppm_y * 0.0254 - 1200) < 0.01
