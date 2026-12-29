"""Output create_pdf.py can consume, when the submodule is checked out.

The test does not download weights or run the ncnn binary. A lossless PNG
that is already 2976×4160 takes the skip path and only gains DPI metadata.
"""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from card_upscaler.deck import build_pdf_command, create_pdf_script, write_proxy_pdf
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


def _pdf_page_count(path: Path) -> int:
    data = path.read_bytes()
    return data.count(b"/Type /Page") - data.count(b"/Type /Pages")


def test_letter_pdf_without_a_back_image_has_no_blank_pages(tmp_path):
    front = tmp_path / "front"
    back = tmp_path / "back"
    double = tmp_path / "double"
    front.mkdir()
    back.mkdir()
    double.mkdir()
    Image.new("RGB", (745, 1040), (200, 30, 30)).save(front / "1Lightning Bolt1.png")
    Image.new("RGB", (745, 1040), (30, 30, 200)).save(front / "2Counterspell1.png")
    output = tmp_path / "proxies.pdf"
    command = build_pdf_command(
        sys.executable,
        create_pdf_script(),
        front=front,
        back=back,
        double_sided=double,
        output=output,
        only_fronts=True,
    )
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = str(SUBMODULE)
    completed = subprocess.run(command, cwd=str(SUBMODULE), env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert output.is_file()
    # Two cards fit on one letter 4×2 sheet. Without --only_fronts this PDF is
    # two pages, and the second page is a blank card back.
    assert _pdf_page_count(output) == 1


def test_letter_pdf_without_only_fronts_inserts_a_blank_back_page(tmp_path):
    front = tmp_path / "front"
    back = tmp_path / "back"
    double = tmp_path / "double"
    front.mkdir()
    back.mkdir()
    double.mkdir()
    Image.new("RGB", (745, 1040), (200, 30, 30)).save(front / "1Lightning Bolt1.png")
    output = tmp_path / "duplex.pdf"
    command = build_pdf_command(
        sys.executable,
        create_pdf_script(),
        front=front,
        back=back,
        double_sided=double,
        output=output,
    )
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = str(SUBMODULE)
    completed = subprocess.run(command, cwd=str(SUBMODULE), env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert _pdf_page_count(output) == 2


def test_mixed_deck_letter_pdf_has_no_blank_back_page(tmp_path):
    front = tmp_path / "front"
    back = tmp_path / "back"
    double = tmp_path / "double"
    front.mkdir()
    back.mkdir()
    double.mkdir()
    for index in range(1, 9):
        Image.new("RGB", (745, 1040), (200, 30, 30)).save(front / f"{index}Mountain{index}1.png")
    Image.new("RGB", (745, 1040), (30, 30, 200)).save(front / "9Delver of Secrets1.png")
    Image.new("RGB", (745, 1040), (30, 200, 30)).save(double / "9Delver of Secrets1.png")
    output = tmp_path / "proxies.pdf"
    write_proxy_pdf(
        create_pdf_script(),
        front=front,
        back=back,
        double_sided=double,
        output=output,
        work_dir=tmp_path / "work",
        cwd=SUBMODULE,
    )
    assert output.is_file()
    # Eight single-sided cards fill the first letter sheet. That sheet's back
    # has no card art, so it is omitted. The double-sided card is on the next
    # sheet, whose back stays. create_pdf.py alone would write four pages.
    assert _pdf_page_count(output) == 3
