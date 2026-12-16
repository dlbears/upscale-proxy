"""JSON and CSV sidecars keyed by filename."""

import json
from pathlib import Path

import pytest

from card_upscaler.auto import choose_model, load_sidecar, row_for
from card_upscaler.models import ANIMEVIDEO_V3, REALESRGAN_X4PLUS, ULTRASHARP_4X


def test_json_object_keyed_by_filename(tmp_path: Path):
    path = tmp_path / "sidecar.json"
    path.write_text(
        json.dumps(
            {
                "Modern.png": {"set_code": "woe", "released_at": "2023-09-08"},
                "Faces.png": {"set_code": "spm", "released_at": "2019-01-01", "model": None},
                "subdir/Manual.png": {"model": "high-fidelity"},
            }
        ),
        encoding="utf-8",
    )
    rows = load_sidecar(path)
    assert choose_model(file_size=9_000_000, **_fields(rows, "Modern.png")) == ULTRASHARP_4X
    assert choose_model(file_size=100, **_fields(rows, "Faces.png")) == REALESRGAN_X4PLUS
    assert choose_model(file_size=100, **_fields(rows, "Manual.png")) == "high-fidelity-4x"


def test_json_list_and_wrapped_list(tmp_path: Path):
    listed = tmp_path / "list.json"
    listed.write_text(
        json.dumps(
            [
                {"filename": "Old.png", "set_code": "mh2", "released_at": "2021-06-18"},
                {"file": "Tiny.png", "released_at": ""},
            ]
        ),
        encoding="utf-8",
    )
    rows = load_sidecar(listed)
    assert choose_model(file_size=100, **_fields(rows, "Old.png")) == ANIMEVIDEO_V3
    assert choose_model(file_size=100, **_fields(rows, "Tiny.png")) == ULTRASHARP_4X

    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(
        json.dumps({"cards": [{"name": "Scan.png", "release_date": "2020-01-01"}]}),
        encoding="utf-8",
    )
    wrapped_rows = load_sidecar(wrapped)
    assert choose_model(file_size=100, **_fields(wrapped_rows, "Scan.png")) == ANIMEVIDEO_V3


def test_csv_header_and_model_column(tmp_path: Path):
    path = tmp_path / "sidecar.csv"
    path.write_text(
        "Filename,Set_Code,Released_At,Model\n"
        "Photo.png,MSC,2024-01-01,\n"
        "Flat.png,,2022-01-01,ultrasharp\n"
        "Plain.png,,,\n",
        encoding="utf-8",
    )
    rows = load_sidecar(path)
    assert choose_model(file_size=100, **_fields(rows, "Photo.png")) == REALESRGAN_X4PLUS
    # Sidecar model wins over the old date that would otherwise select AnimeVideo.
    assert choose_model(file_size=5_000_000, **_fields(rows, "Flat.png")) == ULTRASHARP_4X
    assert choose_model(file_size=AUTO_SIZE, **_fields(rows, "Plain.png")) == ANIMEVIDEO_V3


def test_missing_filename_is_an_error(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"set_code": "spm"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="filename"):
        load_sidecar(path)


def test_unknown_filename_has_no_metadata():
    assert row_for({}, "Missing.png") == {}


AUTO_SIZE = 1_350_000


def _fields(rows: dict, filename: str) -> dict:
    row = row_for(rows, filename)
    return {
        "sidecar_model": row.get("model"),
        "set_code": row.get("set_code"),
        "released_at": row.get("released_at"),
    }
