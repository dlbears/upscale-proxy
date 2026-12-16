"""The invocations from the CLI contract."""

import subprocess
import sys
from pathlib import Path

from card_upscaler.cli import main

REPO = Path(__file__).resolve().parents[1]


def test_required_invocations(monkeypatch, tmp_path, capsys):
    captured = []

    def fake(input_dir, output_dir, **kwargs):
        captured.append((Path(input_dir), Path(output_dir), kwargs))
        return []

    monkeypatch.setattr("card_upscaler.cli.upscale_folder", fake)
    source = tmp_path / "fetched_cards"
    dest = tmp_path / "upscaled_cards"
    source.mkdir()

    assert main(["upscale", "--input", str(source), "--output", str(dest)]) == 0
    assert captured[-1][2]["dpi"] == 1200
    assert captured[-1][2]["quality"] == "max"
    assert captured[-1][2]["model"] is None

    assert main(
        [
            "upscale",
            "--input",
            str(source),
            "--output",
            str(dest),
            "--dpi",
            "1200",
            "--quality",
            "max",
        ]
    ) == 0
    assert captured[-1][2]["dpi"] == 1200
    assert captured[-1][2]["quality"] == "max"

    assert main(
        ["upscale", "--input", str(source), "--output", str(dest), "--model", "ultrasharp"]
    ) == 0
    assert captured[-1][2]["model"] == "ultrasharp"


def test_fast_flag_overrides_quality_max(monkeypatch, tmp_path):
    captured = {}

    def fake(input_dir, output_dir, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr("card_upscaler.cli.upscale_folder", fake)
    source = tmp_path / "in"
    source.mkdir()
    assert main(
        ["upscale", "--input", str(source), "--output", str(tmp_path / "out"), "--quality", "max", "--fast"]
    ) == 0
    assert captured["quality"] == "fast"


def test_setup_command(monkeypatch, capsys):
    monkeypatch.setattr("card_upscaler.engine.ensure_installed", lambda: ["realesrgan-ncnn-vulkan"])
    assert main(["setup"]) == 0
    assert "Downloaded" in capsys.readouterr().out


def test_passes_above_two_is_rejected(tmp_path):
    source = tmp_path / "in"
    source.mkdir()
    code = main(
        [
            "upscale",
            "--input",
            str(source),
            "--output",
            str(tmp_path / "out"),
            "--passes",
            "3",
        ]
    )
    assert code == 1


def test_module_help():
    for args in (
        ["-m", "card_upscaler", "--help"],
        ["-m", "card_upscaler", "upscale", "--help"],
        ["-m", "card_upscaler", "setup", "--help"],
    ):
        completed = subprocess.run(
            [sys.executable, *args],
            cwd=REPO,
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr
