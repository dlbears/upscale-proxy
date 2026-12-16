"""Cardwright-compatible model selection and sidecar metadata.

Decision order matches Cardwright's ``upscale.py``:

1. Set code in {msc, spm, mar} selects Real-ESRGAN x4+ (photorealistic art).
2. A release date, when present, is authoritative. On or after 2023-06-01
   selects UltraSharp; an earlier date selects AnimeVideo v3. File size is
   not consulted once a date is known.
3. With no date, a file under 1.35 MB (1,350,000 bytes) selects UltraSharp.
   At or above that size, and when size is also missing, AnimeVideo v3.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date, datetime
from pathlib import Path

from card_upscaler.models import (
    ANIMEVIDEO_V3,
    REALESRGAN_X4PLUS,
    ULTRASHARP_4X,
    resolve_model_id,
)

# Scryfall switched from paper scans to official digital renders with LTR.
RENDER_ERA_START = date(2023, 6, 1)

# Decimal megabytes, matching Cardwright's AUTO_DIGITAL_MAX_BYTES and the
# ``size/1e6`` readout it logs. 1.35 MB is 1_350_000 bytes, not 1.35 MiB.
AUTO_DIGITAL_MAX_BYTES = 1_350_000

REALISTIC_SETS = frozenset({"msc", "spm", "mar"})

_FILENAME_KEYS = ("filename", "file", "name", "image")
_SET_KEYS = ("set_code", "set", "setcode")
_DATE_KEYS = ("released_at", "released", "release_date", "date")
_MODEL_KEYS = ("model", "model_name")
_LIST_KEYS = ("cards", "images", "files", "rows")
_AUTO_NAMES = frozenset({"", "auto", "automatic"})


def normalize_set_code(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def coerce_date(value: object) -> date | None:
    """Parse a release date. Unparseable values count as missing."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None
    return None


def auto_select(
    set_code: object = None,
    released_at: object = None,
    file_size: int | None = None,
) -> str:
    """Return the canonical model id Cardwright would pick."""
    code = normalize_set_code(set_code)
    if code in REALISTIC_SETS:
        return REALESRGAN_X4PLUS

    released = coerce_date(released_at)
    if released is not None:
        if released >= RENDER_ERA_START:
            return ULTRASHARP_4X
        return ANIMEVIDEO_V3

    if file_size is not None and file_size < AUTO_DIGITAL_MAX_BYTES:
        return ULTRASHARP_4X
    return ANIMEVIDEO_V3


def choose_model(
    *,
    cli_model: str | None = None,
    sidecar_model: str | None = None,
    set_code: object = None,
    released_at: object = None,
    file_size: int | None = None,
) -> str:
    """Apply override priority: CLI, then sidecar model, then auto."""
    if cli_model is not None and str(cli_model).strip().lower() not in _AUTO_NAMES:
        return resolve_model_id(str(cli_model))
    if sidecar_model is not None and str(sidecar_model).strip():
        return resolve_model_id(str(sidecar_model))
    return auto_select(set_code, released_at, file_size)


def explain_choice(
    *,
    cli_model: str | None = None,
    sidecar_model: str | None = None,
    set_code: object = None,
    released_at: object = None,
    file_size: int | None = None,
) -> tuple[str, str]:
    """Return ``(model id, short reason)`` for logging."""
    model_id = choose_model(
        cli_model=cli_model,
        sidecar_model=sidecar_model,
        set_code=set_code,
        released_at=released_at,
        file_size=file_size,
    )
    if cli_model is not None and str(cli_model).strip().lower() not in _AUTO_NAMES:
        return model_id, "manual"
    if sidecar_model is not None and str(sidecar_model).strip():
        return model_id, "sidecar"
    code = normalize_set_code(set_code)
    if code in REALISTIC_SETS:
        return model_id, f"set {code}"
    released = coerce_date(released_at)
    if released is not None:
        return model_id, f"released {released.isoformat()}"
    if file_size is None:
        return model_id, "no date or file size"
    return model_id, f"{file_size / 1_000_000:.2f} MB"


def load_sidecar(path: Path) -> dict[str, dict]:
    """Load a JSON or CSV sidecar keyed by filename.

    Each row may include ``set_code``, ``released_at``, and an optional
    ``model``. The returned dict is keyed by the file's basename.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return _parse_csv(text)
    if suffix == ".json":
        return _parse_json(text)
    try:
        return _parse_json(text)
    except json.JSONDecodeError:
        return _parse_csv(text)


def row_for(rows: dict[str, dict], filename: str) -> dict:
    if filename in rows:
        return rows[filename]
    base = Path(filename).name
    if base in rows:
        return rows[base]
    return {}


def _blank_to_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _lower_map(raw: dict) -> dict[str, object]:
    lowered: dict[str, object] = {}
    for key, value in raw.items():
        if key is None:
            continue
        lowered[str(key).strip().lower()] = value
    return lowered


def _pick(raw: dict, keys: tuple[str, ...]) -> object:
    lowered = _lower_map(raw)
    for key in keys:
        if key in lowered and lowered[key] not in (None, ""):
            return lowered[key]
    return None


def _add_row(rows: dict[str, dict], item: dict, filename: str | None) -> None:
    name = filename or _pick(item, _FILENAME_KEYS)
    if name is None or not str(name).strip():
        raise ValueError("sidecar row is missing a filename")
    base = Path(str(name).strip()).name
    rows[base] = {
        "set_code": _blank_to_none(_pick(item, _SET_KEYS)),
        "released_at": _blank_to_none(_pick(item, _DATE_KEYS)),
        "model": _blank_to_none(_pick(item, _MODEL_KEYS)),
    }


def _parse_json(text: str) -> dict[str, dict]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"sidecar JSON could not be parsed: {exc}") from exc
    rows: dict[str, dict] = {}
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("sidecar JSON list items must be objects")
            _add_row(rows, item, filename=None)
        return rows
    if not isinstance(data, dict):
        raise ValueError("sidecar JSON must be an object or a list")
    if not data:
        return {}
    for key in _LIST_KEYS:
        nested = data.get(key)
        if isinstance(nested, list):
            for item in nested:
                if not isinstance(item, dict):
                    raise ValueError("sidecar JSON list items must be objects")
                _add_row(rows, item, filename=None)
            return rows
    if all(isinstance(value, dict) for value in data.values()):
        for name, item in data.items():
            _add_row(rows, item, filename=str(name))
        return rows
    _add_row(rows, data, filename=None)
    return rows


def _parse_csv(text: str) -> dict[str, dict]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("sidecar CSV needs a header row")
    rows: dict[str, dict] = {}
    for raw in reader:
        if raw is None:
            continue
        if all(not str(value or "").strip() for value in raw.values() if value is not None):
            continue
        _add_row(rows, raw, filename=None)
    return rows
