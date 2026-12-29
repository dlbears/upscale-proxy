"""PRISM marks. No GPU and no network: the fixture is synthetic."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from card_upscaler.cli import main
from card_upscaler.deck import run_deck
from card_upscaler.prism import (
    CARD_FULL_WIDTH_MM,
    FIRST_SLOT_OFFSET_MM,
    PROXY_MARK_COLOR,
    SLOT_PITCH_MM,
    STRIPE_THICKNESS_MM,
    STRIPE_VISIBLE_MM,
    layout_for_face,
    load_prism,
    mark_directory,
    paint_directory,
    normalize_card_name,
    render_for_print,
    render_full_bleed,
)

FACE = (10, 20, 30)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)


def _prism(tmp_path: Path, cards: list[dict], **extra) -> Path:
    body = {
        "name": "Fixture",
        "preferences": {"stripeStartCorner": extra.pop("corner", "top-right")},
        "useProxies": extra.pop("useProxies", False),
        "useProxyMarks": extra.pop("useProxyMarks", False),
        "usePoolMarks": extra.pop("usePoolMarks", False),
        "splitGroups": extra.pop("splitGroups", []),
        "decks": extra.pop("decks", []),
        "cards": cards,
    }
    body.update(extra)
    path = tmp_path / "prism.json"
    path.write_text(json.dumps({"prism": body}), encoding="utf-8")
    return path


def _stripe(position, color, mark_type="stripe", **extra):
    item = {"position": position, "color": color, "markType": mark_type, "side": extra.pop("side", "a")}
    item.update(extra)
    return item


def _face(width, height, color=FACE):
    return Image.new("RGB", (width, height), color)


def _stripe_row(layout, position, top_down=True):
    index = position - 1 if position <= 24 else position - 25
    offset = FIRST_SLOT_OFFSET_MM + index * SLOT_PITCH_MM
    thickness = STRIPE_THICKNESS_MM * layout.px_per_mm
    if top_down:
        top = layout.cut_top + offset * layout.px_per_mm
    else:
        top = layout.cut_bottom - offset * layout.px_per_mm - thickness
    return int(top + thickness / 2)


def test_normalize_strips_the_back_face_and_printing_suffix():
    assert normalize_card_name("Bala Ged Recovery // Bala Ged Sanctuary") == "bala ged recovery"
    assert normalize_card_name("Sol Ring (C21) 263 *F*") == "sol ring"


def test_filenames_match_fetch_copies_and_ignore_other_cards(tmp_path):
    path = _prism(
        tmp_path,
        [
            {"name": "Lightning Bolt", "stripes": [_stripe(1, "#FF0000")]},
            {"name": "Bolt", "stripes": [_stripe(2, "#00FF00")]},
            {
                "name": "Bala Ged Recovery // Bala Ged Sanctuary",
                "stripes": [_stripe(3, "#0000FF")],
            },
            {"name": "Sol Ring (C21) 263", "stripes": [_stripe(4, "#FFFFFF")]},
        ],
    )
    prism = load_prism(path)
    assert prism.card_for_filename("1Lightning Bolt1.png").name == "Lightning Bolt"
    assert prism.card_for_filename("1Lightning Bolt2.png").name == "Lightning Bolt"
    assert prism.card_for_filename("Lightning Bolt.png").name == "Lightning Bolt"
    assert prism.card_for_filename("12Bolt3.png").name == "Bolt"
    assert prism.card_for_filename("1Bala Ged Recovery  Bala Ged Sanctuary1.png").normalized_name == (
        "bala ged recovery"
    )
    assert prism.card_for_filename("4Sol Ring1.png").normalized_name == "sol ring"
    assert prism.card_for_filename("2Island1.png") is None


def test_stripe_crosses_the_bleed_and_the_print_file_keeps_the_face(tmp_path):
    path = _prism(tmp_path, [{"name": "Ancient Tomb", "stripes": [_stripe(1, "#FF0000")]}])
    prism = load_prism(path)
    card = prism.cards[0]
    face = _face(2976, 4160)
    full = render_full_bleed(face, card, prism)
    layout = layout_for_face(2976, 4160)
    assert full.size == (layout.width, layout.height) == (3264, 4442)
    assert round(CARD_FULL_WIDTH_MM / 25.4 * 1200) == 3264
    # A true 88 mm face at this scale is 4157 px; the bleed around that face is 4439.
    assert round(88 * (3264 / CARD_FULL_WIDTH_MM)) == 4157
    assert 141 + 4157 + 141 == 4439

    row = _stripe_row(layout, 1)
    assert full.getpixel((full.width - 1, row)) == RED
    assert full.getpixel((0, row)) == FACE

    printed = render_for_print(face, card, prism)
    assert printed.size == (2976, 4160)
    face_row = row - layout.paste_top
    assert printed.getpixel((2975, face_row)) == RED
    visible = int(STRIPE_VISIBLE_MM * layout.px_per_mm)
    assert printed.getpixel((2976 - visible - 8, face_row)) == FACE
    assert printed.getpixel((1488, 2080)) == FACE


def test_side_b_slot_and_bottom_corner_follow_position_not_the_side_field(tmp_path):
    path = _prism(
        tmp_path,
        [
            {
                "name": "Dot Card",
                "stripes": [
                    _stripe(2, "#00FF00", "dot", side="b", groupId="g"),
                    {"position": 2, "markType": "membership", "side": "b", "groupId": "g"},
                    _stripe(2, "#0000FF", "dot", side="b", groupId="g"),
                ],
            }
        ],
    )
    prism = load_prism(path)
    face = _face(630, 880)
    full = render_full_bleed(face, prism.cards[0], prism)
    layout = layout_for_face(630, 880)
    row = _stripe_row(layout, 2)
    # Position 2 is a Side A slot, so the dot sits on the right even though side is "b".
    assert full.getpixel((full.width - 1, row)) == FACE
    first = layout.cut_right - 7.2 * layout.px_per_mm
    second = layout.cut_right - (7.2 + 2.6) * layout.px_per_mm
    assert full.getpixel((int(first), row)) == GREEN
    assert full.getpixel((int(second), row)) == BLUE

    left = _prism(tmp_path, [{"name": "Left", "stripes": [_stripe(25, "#FF0000")]}])
    left_prism = load_prism(left)
    left_full = render_full_bleed(face, left_prism.cards[0], left_prism)
    left_row = _stripe_row(layout, 25)
    assert left_full.getpixel((0, left_row)) == RED
    assert left_full.getpixel((left_full.width - 1, left_row)) == FACE

    bottom = _prism(
        tmp_path,
        [{"name": "Bottom", "stripes": [_stripe(1, "#FF0000")]}],
        corner="bottom-left",
    )
    bottom_prism = load_prism(bottom)
    bottom_full = render_full_bleed(face, bottom_prism.cards[0], bottom_prism)
    bottom_row = _stripe_row(layout, 1, top_down=False)
    assert bottom_full.getpixel((0, bottom_row)) == RED
    assert bottom_full.getpixel((bottom_full.width - 1, bottom_row)) == FACE


def test_membership_only_is_not_rewritten_and_holes_follow_the_flags(tmp_path):
    plain = tmp_path / "cards"
    plain.mkdir()
    image = plain / "1Memory1.png"
    _face(80, 112).save(image)
    before = image.read_bytes()
    mark_directory(
        plain,
        load_prism(_prism(tmp_path, [{"name": "Memory", "stripes": [{"position": 1, "markType": "membership"}]}])),
    )
    assert image.read_bytes() == before

    folder = tmp_path / "holes"
    folder.mkdir()
    shared = folder / "1Shared1.png"
    single = folder / "1Only1.png"
    tiered = folder / "1Tiered1.png"
    for path in (shared, single, tiered):
        _face(630, 880).save(path)
    prism = load_prism(
        _prism(
            tmp_path,
            [
                {"name": "Shared", "stripes": [_stripe(1, "#FF0000")]},
                {"name": "Only", "stripes": [_stripe(2, "#FF0000")]},
                {"name": "Tiered", "stripes": [_stripe(3, "#FF0000")]},
            ],
            useProxies=True,
            useProxyMarks=True,
            usePoolMarks=True,
            decks=[
                {
                    "id": "d1",
                    "cards": [
                        {"name": "Shared", "quantity": 1},
                        {"name": "Only", "quantity": 1},
                        {"name": "Tiered", "quantity": 2},
                    ],
                },
                {
                    "id": "d2",
                    "cards": [
                        {"name": "Shared", "quantity": 1},
                        {"name": "Tiered", "quantity": 1},
                    ],
                },
            ],
        )
    )
    assert mark_directory(folder, prism) == 3
    layout = layout_for_face(630, 880)
    proxy_x = int(layout.cut_left + 0.15 * layout.cut_width - layout.paste_left)
    proxy_y = int(layout.cut_top + 0.05 * layout.cut_height - layout.paste_top)
    pool_y = int(layout.cut_top + 0.95 * layout.cut_height - layout.paste_top)
    with Image.open(shared) as shared_image:
        assert shared_image.getpixel((proxy_x, proxy_y)) == PROXY_MARK_COLOR
        assert shared_image.getpixel((proxy_x, pool_y)) == (0xEE, 0xEE, 0xEE)
    with Image.open(single) as single_image:
        assert single_image.getpixel((proxy_x, proxy_y)) == PROXY_MARK_COLOR
        assert single_image.getpixel((proxy_x, pool_y)) == FACE
    with Image.open(tiered) as tiered_image:
        assert tiered_image.getpixel((proxy_x, pool_y)) == FACE


def test_directory_marks_copies_and_leaves_unnamed_files(tmp_path):
    folder = tmp_path / "front"
    folder.mkdir()
    outside = tmp_path / "already-upscaled"
    outside.mkdir()
    _face(120, 168).save(folder / "1Lightning Bolt1.png")
    _face(120, 168).save(folder / "1Lightning Bolt2.png")
    _face(120, 168).save(folder / "2Island1.png")
    _face(120, 168).save(outside / "1Lightning Bolt1.png")
    island = (folder / "2Island1.png").read_bytes()
    untouched = (outside / "1Lightning Bolt1.png").read_bytes()

    marked = mark_directory(
        folder,
        load_prism(_prism(tmp_path, [{"name": "Lightning Bolt", "stripes": [_stripe(1, "#FF0000")]}])),
    )
    assert marked == 2
    for name in ("1Lightning Bolt1.png", "1Lightning Bolt2.png"):
        layout = layout_for_face(120, 168)
        row = _stripe_row(layout, 1) - layout.paste_top
        with Image.open(folder / name) as image:
            assert image.size == (120, 168)
            assert image.getpixel((119, row)) == RED
    assert (folder / "2Island1.png").read_bytes() == island
    assert (outside / "1Lightning Bolt1.png").read_bytes() == untouched


def test_paint_directory_leaves_the_source_upscales(tmp_path):
    source = tmp_path / "source"
    marked = tmp_path / "marked"
    source.mkdir()
    _face(120, 168).save(source / "1Lightning Bolt1.png")
    _face(120, 168).save(source / "2Island1.png")
    bolt = (source / "1Lightning Bolt1.png").read_bytes()
    island = (source / "2Island1.png").read_bytes()
    prism = load_prism(_prism(tmp_path, [{"name": "Lightning Bolt", "stripes": [_stripe(1, "#FF0000")]}]))

    assert paint_directory(source, marked, prism) == 1
    assert (source / "1Lightning Bolt1.png").read_bytes() == bolt
    assert (marked / "2Island1.png").read_bytes() == island
    layout = layout_for_face(120, 168)
    row = _stripe_row(layout, 1) - layout.paste_top
    with Image.open(marked / "1Lightning Bolt1.png") as image:
        assert image.getpixel((119, row)) == RED

    green = load_prism(_prism(tmp_path, [{"name": "Lightning Bolt", "stripes": [_stripe(1, "#00FF00")]}]))
    assert paint_directory(source, marked, green) == 1
    assert (source / "1Lightning Bolt1.png").read_bytes() == bolt
    with Image.open(marked / "1Lightning Bolt1.png") as image:
        assert image.getpixel((119, row)) == GREEN


def test_missing_prism_fails_before_fetch_clears_images(monkeypatch, tmp_path):
    root = tmp_path / "silhouette"
    front = root / "game" / "front"
    front.mkdir(parents=True)
    Image.new("RGB", (4, 4), "blue").save(front / "keep.png")
    monkeypatch.setattr("card_upscaler.deck.submodule_root", lambda: root)
    deck = tmp_path / "deck.txt"
    deck.write_text("Lightning Bolt\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        run_deck(str(deck), tmp_path / "out.pdf", prism=tmp_path / "missing.json", work=tmp_path / "work")
    assert (front / "keep.png").is_file()


def test_cli_passes_prism_and_run_deck_marks_the_pdf_inputs(monkeypatch, tmp_path):
    seen = {}

    def fake_run(deck, output, **kwargs):
        seen.update(kwargs)
        return 0

    monkeypatch.setattr("card_upscaler.cli.run_deck", fake_run)
    prism = tmp_path / "prism.json"
    prism.write_text("{}", encoding="utf-8")
    pdf = tmp_path / "out.pdf"
    assert main(["deck", "--deck", "https://example.com/deck", "--output", str(pdf), "--prism", str(prism)]) == 0
    assert seen["prism"] == prism

    root = tmp_path / "silhouette"
    front = root / "game" / "front"
    double = root / "game" / "double_sided"
    front.mkdir(parents=True)
    double.mkdir(parents=True)
    (root / "plugins" / "mtg").mkdir(parents=True)
    fetch_py = root / "plugins" / "mtg" / "fetch.py"
    pdf_py = root / "create_pdf.py"
    fetch_py.write_text("raise SystemExit(0)\n", encoding="utf-8")
    pdf_py.write_text("raise SystemExit(0)\n", encoding="utf-8")
    monkeypatch.setattr("card_upscaler.deck.submodule_root", lambda: root)

    calls = {"fetch": 0, "upscale": 0, "pdf_front": None}

    def fake_subprocess(command, **kwargs):
        if command[1] == str(fetch_py):
            calls["fetch"] += 1
            names = [
                line.strip()
                for line in Path(command[2]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for index, name in enumerate(names, start=1):
                Image.new("RGB", (8, 8), FACE).save(front / f"{index}{name}1.png")
                if name == "Lightning Bolt":
                    Image.new("RGB", (8, 8), FACE).save(double / f"{index}{name}1.png")
        if "--front_dir_path" in command:
            calls["pdf_front"] = command[command.index("--front_dir_path") + 1]
        if "--output_path" in command:
            output = Path(command[command.index("--output_path") + 1])
            if "--output_images" in command:
                output.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), FACE).save(output / "page1.png")
                Image.new("RGB", (8, 8), FACE).save(output / "page2.png")
            else:
                output.write_bytes(b"%PDF-1.4\n")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def fake_upscale(src, dest, **kwargs):
        calls["upscale"] += 1
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for image in Path(src).iterdir():
            if image.suffix.lower() == ".png":
                _face(630, 880).save(dest / image.name, dpi=(1200, 1200))
        return [{"output": "x", "model": "m", "reason": "t", "skipped": False}]

    monkeypatch.setattr("card_upscaler.deck.subprocess.run", fake_subprocess)
    monkeypatch.setattr("card_upscaler.deck.upscale_folder", fake_upscale)

    deck = tmp_path / "deck.txt"
    deck.write_text("Lightning Bolt\nIsland\n", encoding="utf-8")
    work = tmp_path / "work"
    fetched = front / "1Lightning Bolt1.png"
    assert run_deck(str(deck), tmp_path / "proxies.pdf", prism=path_for(tmp_path), work=work) == 0
    assert fetched.stat().st_size < 1000
    assert calls == {"fetch": 1, "upscale": 2, "pdf_front": str(work / "marked" / "front")}
    layout = layout_for_face(630, 880)
    row = _stripe_row(layout, 1) - layout.paste_top
    source_bolt = work / "source" / "front" / "1Lightning Bolt1.png"
    with Image.open(source_bolt) as image:
        assert image.size == (630, 880)
        assert image.getpixel((629, row)) == FACE
    source_bytes = source_bolt.read_bytes()
    with Image.open(work / "marked" / "front" / "1Lightning Bolt1.png") as image:
        assert image.size == (630, 880)
        assert image.getpixel((629, row)) == RED
    with Image.open(work / "marked" / "double_sided" / "1Lightning Bolt1.png") as image:
        assert image.getpixel((629, row)) == RED
    plain = tmp_path / "plain.png"
    _face(630, 880).save(plain, dpi=(1200, 1200))
    assert (work / "source" / "front" / "2Island1.png").read_bytes() == plain.read_bytes()
    assert (work / "marked" / "front" / "2Island1.png").read_bytes() == plain.read_bytes()

    Image.new("RGB", (4, 4), "blue").save(front / "sentinel.png")
    green = _prism(tmp_path, [{"name": "Lightning Bolt", "stripes": [_stripe(1, "#00FF00")]}])
    assert run_deck(str(deck), tmp_path / "proxies.pdf", prism=green, work=work) == 0
    assert calls["fetch"] == 1
    assert calls["upscale"] == 2
    assert (front / "sentinel.png").is_file()
    assert source_bolt.read_bytes() == source_bytes
    with Image.open(work / "marked" / "front" / "1Lightning Bolt1.png") as image:
        assert image.getpixel((629, row)) == GREEN

    deck.write_text("Lightning Bolt\nIsland\nSol Ring\n", encoding="utf-8")
    assert run_deck(str(deck), tmp_path / "proxies.pdf", prism=green, work=work) == 0
    assert calls["fetch"] == 2
    assert (front / "sentinel.png").is_file()
    assert (work / "source" / "front" / "1Lightning Bolt1.png").is_file()
    marked_front = work / "marked" / "front"
    assert (marked_front / "1Lightning Bolt1.png").is_file()
    Image.new("RGB", (8, 8), "green").save(work / "source" / "front" / "9OldCard1.png")
    Image.new("RGB", (8, 8), "green").save(front / "9OldCard1.png")
    smaller = tmp_path / "smaller.txt"
    smaller.write_text("Lightning Bolt\n", encoding="utf-8")
    pdf_fronts = []

    original_subprocess = fake_subprocess

    def tracking_subprocess(command, **kwargs):
        if "--front_dir_path" in command:
            pdf_front = Path(command[command.index("--front_dir_path") + 1])
            pdf_fronts.append(sorted(path.name for path in pdf_front.iterdir() if path.suffix.lower() == ".png"))
        return original_subprocess(command, **kwargs)

    monkeypatch.setattr("card_upscaler.deck.subprocess.run", tracking_subprocess)
    assert run_deck(str(smaller), tmp_path / "proxies.pdf", prism=green, work=work) == 0
    assert calls["fetch"] == 3
    assert pdf_fronts[-1] == ["1Lightning Bolt1.png"]
    assert (work / "source" / "front" / "2Island1.png").is_file()
    assert (work / "source" / "front" / "9OldCard1.png").is_file()
    assert (front / "2Island1.png").is_file()
    assert (front / "9OldCard1.png").is_file()
    assert not (marked_front / "2Island1.png").exists()
    assert not (marked_front / "9OldCard1.png").exists()


def path_for(tmp_path: Path) -> Path:
    return _prism(tmp_path, [{"name": "Lightning Bolt", "stripes": [_stripe(1, "#FF0000")]}])


def test_reject_a_file_that_is_not_a_prism_export(tmp_path):
    path = tmp_path / "notes.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing prism"):
        load_prism(path)


def test_module_help_mentions_prism():
    completed = subprocess.run(
        [sys.executable, "-m", "card_upscaler", "deck", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--prism" in completed.stdout
    assert "source" in completed.stdout
