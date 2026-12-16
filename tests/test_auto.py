"""Auto selection matches Cardwright's priority, including ties and the size boundary."""

from datetime import date, datetime

import pytest

from card_upscaler.auto import (
    AUTO_DIGITAL_MAX_BYTES,
    RENDER_ERA_START,
    auto_select,
    choose_model,
)
from card_upscaler.models import ANIMEVIDEO_V3, REALESRGAN_X4PLUS, ULTRASHARP_4X

# (set_code, released_at, file_size, expected)
# Ties are rows where more than one signal is present. Priority is set code,
# then a present release date (file size ignored), then file size.
CASES = [
    pytest.param("msc", "2020-01-01", 5_000_000, REALESRGAN_X4PLUS, id="set-msc-beats-old-date-and-large-file"),
    pytest.param("SPM", "2024-09-01", 100, REALESRGAN_X4PLUS, id="set-spm-case-and-modern-date"),
    pytest.param(" mar ", None, 100, REALESRGAN_X4PLUS, id="set-mar-whitespace"),
    pytest.param("dmu", "2023-06-01", 5_000_000, ULTRASHARP_4X, id="date-boundary-inclusive-beats-large-file"),
    pytest.param("dmu", date(2023, 6, 1), 5_000_000, ULTRASHARP_4X, id="date-object-boundary"),
    pytest.param("dmu", datetime(2024, 1, 2, 15, 0), 5_000_000, ULTRASHARP_4X, id="datetime-modern-beats-large-file"),
    pytest.param("dmu", "2023-05-31", 100, ANIMEVIDEO_V3, id="old-date-beats-small-file"),
    pytest.param("woe", "2023-09-08", 2_000_000, ULTRASHARP_4X, id="modern-date"),
    pytest.param(None, None, AUTO_DIGITAL_MAX_BYTES - 1, ULTRASHARP_4X, id="size-just-under-1.35mb"),
    pytest.param(None, None, AUTO_DIGITAL_MAX_BYTES, ANIMEVIDEO_V3, id="size-at-1.35mb"),
    pytest.param("", "", AUTO_DIGITAL_MAX_BYTES + 1, ANIMEVIDEO_V3, id="size-just-over-1.35mb"),
    pytest.param(None, None, 100, ULTRASHARP_4X, id="missing-metadata-small-file"),
    pytest.param(None, None, None, ANIMEVIDEO_V3, id="missing-date-and-size"),
    pytest.param("", "  ", 100, ULTRASHARP_4X, id="blank-date-falls-through-to-size"),
    pytest.param("dmu", "not-a-date", 100, ULTRASHARP_4X, id="unparseable-date-falls-through-to-size"),
    pytest.param("dmu", "not-a-date", AUTO_DIGITAL_MAX_BYTES, ANIMEVIDEO_V3, id="unparseable-date-large-file"),
    pytest.param("mkm", "2024-02-09", None, ULTRASHARP_4X, id="modern-date-without-size"),
]


def test_threshold_is_decimal_1_35_mb():
    assert AUTO_DIGITAL_MAX_BYTES == 1_350_000
    assert RENDER_ERA_START == date(2023, 6, 1)


@pytest.mark.parametrize(("set_code", "released_at", "file_size", "expected"), CASES)
def test_auto_select(set_code, released_at, file_size, expected):
    assert auto_select(set_code, released_at, file_size) == expected


def test_manual_override_beats_sidecar_set_and_date():
    chosen = choose_model(
        cli_model="ultrasharp",
        sidecar_model="realesrgan-x4plus",
        set_code="msc",
        released_at="2020-01-01",
        file_size=5_000_000,
    )
    assert chosen == ULTRASHARP_4X


def test_sidecar_model_beats_auto():
    chosen = choose_model(
        cli_model=None,
        sidecar_model="high-fidelity",
        set_code=None,
        released_at=None,
        file_size=100,
    )
    assert chosen == "high-fidelity-4x"


def test_auto_keyword_is_not_an_override():
    chosen = choose_model(
        cli_model="auto",
        sidecar_model=None,
        set_code="spm",
        released_at="2018-01-01",
        file_size=100,
    )
    assert chosen == REALESRGAN_X4PLUS


def test_empty_sidecar_model_falls_through():
    chosen = choose_model(
        sidecar_model="",
        set_code=None,
        released_at=None,
        file_size=100,
    )
    assert chosen == ULTRASHARP_4X


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        choose_model(cli_model="upscayl-lite-4x", file_size=100)
