"""Deck command: argument parsing, deck-list parsing, and fetch/PDF argv."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from card_upscaler.cli import main
from card_upscaler.deck import (
    DEFAULT_DECK_JOBS,
    PDF_TEMPLATE,
    _kept_pdf_page_indexes,
    build_fetch_command,
    build_pdf_command,
    create_pdf_script,
    detect_deck_format,
    fetch_script,
    parse_deck_text,
    resolve_deck,
    run_deck,
)

REPO = Path(__file__).resolve().parents[1]


def test_jobs_default_is_the_measured_m4_max_peak():
    assert DEFAULT_DECK_JOBS == 6
    assert DEFAULT_DECK_JOBS > 1


def test_cli_accepts_a_local_deck_and_a_url(monkeypatch, tmp_path):
    seen = {}

    def fake(deck, output, deck_format=None, jobs=None, work=None, prism=None):
        seen["deck"] = deck
        seen["output"] = output
        seen["format"] = deck_format
        seen["jobs"] = jobs
        seen["work"] = work
        seen["prism"] = prism
        return 0

    monkeypatch.setattr("card_upscaler.cli.run_deck", fake)
    deck = tmp_path / "deck.txt"
    deck.write_text("Lightning Bolt\n", encoding="utf-8")
    pdf = tmp_path / "proxies.pdf"

    assert main(["deck", "--deck", str(deck), "--output", str(pdf)]) == 0
    assert seen["deck"] == str(deck)
    assert seen["output"] == pdf
    assert seen["format"] is None
    assert seen["jobs"] is None
    assert seen["prism"] is None

    url = "https://www.moxfield.com/decks/example"
    assert main(["deck", "--deck", url, "--output", str(pdf), "--jobs", "6"]) == 0
    assert seen["deck"] == url
    assert seen["jobs"] == 6


def test_cli_rejects_a_missing_deck_file(tmp_path, capsys):
    code = main(
        ["deck", "--deck", str(tmp_path / "missing.txt"), "--output", str(tmp_path / "out.pdf")]
    )
    assert code == 1
    assert "deck list not found" in capsys.readouterr().err


def test_resolve_url_without_reading_a_file():
    source = resolve_deck("https://archidekt.com/decks/1")
    assert source.format == "url"
    assert source.location == "https://archidekt.com/decks/1"
    assert source.cards == ()


def test_resolve_url_rejects_a_different_format():
    try:
        resolve_deck("https://archidekt.com/decks/1", "mtga")
    except ValueError as exc:
        assert "url format" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_parse_simple_list(tmp_path):
    path = tmp_path / "deck.txt"
    path.write_text("Lightning Bolt\n\n# comment\nCounterspell\n", encoding="utf-8")
    source = resolve_deck(str(path))
    assert source.format == "simple"
    assert [(card.quantity, card.name) for card in source.cards] == [
        (1, "Lightning Bolt"),
        (1, "Counterspell"),
    ]
    assert source.location == str(path.resolve())


def test_parse_mtga_with_set_and_section_headers():
    text = "Deck\n4 Lightning Bolt (CLU) 141\nSideboard:\n2 Negate (STA) 20\n"
    assert detect_deck_format(text) == "mtga"
    cards = parse_deck_text(text, "mtga")
    assert [(card.quantity, card.name, card.set_code, card.collector_number) for card in cards] == [
        (4, "Lightning Bolt", "CLU", "141"),
        (2, "Negate", "STA", "20"),
    ]


def test_parse_mtga_quantity_without_a_set():
    text = "1x Mountain\n2x Island\n"
    assert detect_deck_format(text) == "mtga"
    cards = parse_deck_text(text, "mtga")
    assert [(card.quantity, card.name) for card in cards] == [(1, "Mountain"), (2, "Island")]


def test_parse_mtgo():
    text = "1 Abzan Battle Priest\n2 Witch Enchanter\n"
    assert detect_deck_format(text) == "mtgo"
    cards = parse_deck_text(text, "mtgo")
    assert cards[0].name == "Abzan Battle Priest"
    assert cards[1].quantity == 2


def test_parse_moxfield_keeps_a_non_numeric_collector():
    text = "1 Sol Ring (SLD) 123★\n1 Lulu, Loyal Hollyphant (CLB) 477 *E*\n"
    assert detect_deck_format(text) == "moxfield"
    cards = parse_deck_text(text, "moxfield")
    assert cards[0].collector_number == "123★"
    assert cards[1].collector_number == "477"
    assert cards[1].name == "Lulu, Loyal Hollyphant"


def test_parse_archidekt_tags():
    text = "1x Agadeem's Awakening // Agadeem, the Undercrypt (znr) 90 [Resilience,Land]\n"
    assert detect_deck_format(text) == "archidekt"
    cards = parse_deck_text(text, "archidekt")
    assert cards[0].quantity == 1
    assert cards[0].name == "Agadeem's Awakening // Agadeem, the Undercrypt"
    assert cards[0].set_code == "znr"
    assert cards[0].collector_number == "90"


def test_parse_deckstats():
    text = "//Main\n1 [2XM#310] Ash Barrens\n1 Blinkmoth Nexus\n"
    assert detect_deck_format(text) == "deckstats"
    cards = parse_deck_text(text, "deckstats")
    assert cards[0].set_code == "2XM"
    assert cards[0].collector_number == "310"
    assert cards[0].name == "Ash Barrens"
    assert cards[1].name == "Blinkmoth Nexus"


def test_parse_dek_xml():
    text = """<?xml version="1.0" encoding="utf-8"?>
<Deck>
  <Cards Quantity="4" Name="Lightning Bolt" />
</Deck>
"""
    assert detect_deck_format(text) == "dek"
    cards = parse_deck_text(text, "dek")
    assert cards == [cards[0]]
    assert cards[0].quantity == 4
    assert cards[0].name == "Lightning Bolt"


def test_parse_mpcfill_and_cubecobra_and_scryfall_json():
    mpc = """<order>
  <details><quantity>1</quantity></details>
  <fronts>
    <card><id>abc</id><name>Mountain.png</name><slots>0</slots></card>
  </fronts>
</order>
"""
    assert detect_deck_format(mpc) == "mpcfill_xml"
    assert parse_deck_text(mpc, "mpcfill_xml")[0].name == "Mountain"

    cube = "name,Set,Collector Number\nLightning Bolt,lea,161\n"
    assert detect_deck_format(cube) == "cubecobra_csv"
    bolt = parse_deck_text(cube, "cubecobra_csv")[0]
    assert (bolt.name, bolt.set_code, bolt.collector_number, bolt.quantity) == ("Lightning Bolt", "lea", "161", 1)

    scryfall = '{"entries": {"main": [{"count": 2, "card_digest": {"name": "Bolt", "set": "lea", "collector_number": "161"}}]}}'
    assert detect_deck_format(scryfall) == "scryfall_json"
    parsed = parse_deck_text(scryfall, "scryfall_json")[0]
    assert (parsed.quantity, parsed.name, parsed.set_code) == (2, "Bolt", "lea")


def test_format_override(tmp_path):
    path = tmp_path / "deck.txt"
    path.write_text("1 Lightning Bolt\n", encoding="utf-8")
    source = resolve_deck(str(path), "simple")
    assert source.format == "simple"
    assert source.cards[0].name == "1 Lightning Bolt"


def test_fetch_command_for_a_file_and_a_url(tmp_path):
    path = tmp_path / "deck.txt"
    path.write_text("Lightning Bolt\n", encoding="utf-8")
    source = resolve_deck(str(path))
    command = build_fetch_command(sys.executable, fetch_script(), source)
    assert command[0] == sys.executable
    assert command[1] == str(REPO / "third_party" / "silhouette-card-maker" / "plugins" / "mtg" / "fetch.py")
    assert Path(command[1]).is_file()
    assert command[2] == str(path.resolve())
    assert command[3] == "simple"
    assert "normal" not in command
    assert "small" not in command

    url_source = resolve_deck("https://www.moxfield.com/decks/abc")
    url_command = build_fetch_command(sys.executable, fetch_script(), url_source)
    assert url_command[2:] == ["https://www.moxfield.com/decks/abc", "url"]


def test_pdf_command_uses_letter_4x2_and_four_registration_marks(tmp_path):
    command = build_pdf_command(
        sys.executable,
        create_pdf_script(),
        front=tmp_path / "front",
        back=tmp_path / "back",
        double_sided=tmp_path / "double",
        output=tmp_path / "proxies.pdf",
    )
    assert command[1] == str(REPO / "third_party" / "silhouette-card-maker" / "create_pdf.py")
    assert Path(command[1]).is_file()
    assert _flag(command, "--paper_size") == "letter"
    assert _flag(command, "--card_size") == "standard"
    assert _flag(command, "--registration") == "4"
    assert _flag(command, "--ppi") == "1200"
    assert "--borderless" not in command
    assert "--only_fronts" not in command
    assert "--template" not in command
    assert "letter-standard-v6" not in command
    assert PDF_TEMPLATE == "letter-standard-v6"

    fronts_only = build_pdf_command(
        sys.executable,
        create_pdf_script(),
        front=tmp_path / "front",
        back=tmp_path / "back",
        double_sided=tmp_path / "double",
        output=tmp_path / "proxies.pdf",
        only_fronts=True,
    )
    assert "--only_fronts" in fronts_only

    submodule = REPO / "third_party" / "silhouette-card-maker"
    layouts = json.loads((submodule / "assets" / "layouts.json").read_text(encoding="utf-8"))
    default = layouts["layouts"]["letter"]["standard"]["default"]
    borderless = layouts["layouts"]["letter"]["standard"]["borderless"]
    # utilities.template_name omits the default variant, so version 6 is letter-standard-v6.
    assert default["version"] == 6
    assert default["num_cols"] == 4
    assert default["num_rows"] == 2
    assert borderless["version"] == 2
    assert borderless["num_cols"] == 3
    assert borderless["num_rows"] == 3
    assert (submodule / "cutting_templates" / f"{PDF_TEMPLATE}.studio3").is_file()


def test_run_deck_mocks_fetch_upscale_and_pdf(monkeypatch, tmp_path):
    root = tmp_path / "silhouette"
    front = root / "game" / "front"
    front.mkdir(parents=True)
    Image.new("RGB", (4, 4), "red").save(front / "stale.png")
    (root / "plugins" / "mtg").mkdir(parents=True)
    fetch_py = root / "plugins" / "mtg" / "fetch.py"
    pdf_py = root / "create_pdf.py"
    fetch_py.write_text("raise SystemExit(0)\n", encoding="utf-8")
    pdf_py.write_text("raise SystemExit(0)\n", encoding="utf-8")
    monkeypatch.setattr("card_upscaler.deck.submodule_root", lambda: root)

    calls = []

    def fake_run(command, **kwargs):
        calls.append((list(command), kwargs["cwd"]))
        if command[1] == str(fetch_py):
            Image.new("RGB", (8, 8), "blue").save(front / "1LightningBolt1.png")
        if command[1] == str(pdf_py):
            Path(command[command.index("--output_path") + 1]).write_bytes(b"%PDF-1.4\n")
        return subprocess.CompletedProcess(command, 0, stdout="ok\n", stderr="")

    upscaled = []

    def fake_upscale(src, dest, **kwargs):
        upscaled.append((Path(src), Path(dest), kwargs))
        Path(dest).mkdir(parents=True, exist_ok=True)
        return [{"output": str(Path(dest) / "card.png"), "model": "ultrasharp-4x", "reason": "test", "skipped": False}]

    monkeypatch.setattr("card_upscaler.deck.subprocess.run", fake_run)
    monkeypatch.setattr("card_upscaler.deck.upscale_folder", fake_upscale)

    deck = tmp_path / "deck.txt"
    deck.write_text("Lightning Bolt\n", encoding="utf-8")
    pdf = tmp_path / "proxies.pdf"
    assert run_deck(str(deck), pdf, work=tmp_path / "work") == 0

    assert (front / "stale.png").is_file()
    assert calls[0][0][1:] == [str(fetch_py), str(deck.resolve()), "simple"]
    assert calls[0][1] == str(root)
    assert upscaled[0][2]["quality"] == "max"
    assert upscaled[0][2]["model"] is None
    assert upscaled[0][2]["passes"] == 1
    assert upscaled[0][2]["dpi"] == 1200
    assert upscaled[0][2]["jobs"] == DEFAULT_DECK_JOBS
    assert "fast" not in upscaled[0][2].values()
    pdf_command = calls[1][0]
    assert _flag(pdf_command, "--paper_size") == "letter"
    assert _flag(pdf_command, "--card_size") == "standard"
    assert _flag(pdf_command, "--registration") == "4"
    assert "--borderless" not in pdf_command
    assert "--only_fronts" in pdf_command
    assert _flag(pdf_command, "--ppi") == "1200"
    assert pdf.is_file()
    pdf_front = Path(_flag(pdf_command, "--front_dir_path"))
    assert not (pdf_front / "stale.png").exists()


def test_reused_work_dir_keeps_cache_and_prints_only_the_supplied_deck(monkeypatch, tmp_path):
    root = _stub_silhouette(tmp_path)
    front = root / "game" / "front"
    Image.new("RGB", (4, 4), "green").save(front / "9OldCard1.png")
    monkeypatch.setattr("card_upscaler.deck.submodule_root", lambda: root)

    pdf_fronts = []

    def fake_run(command, **kwargs):
        fetch_py = root / "plugins" / "mtg" / "fetch.py"
        if command[1] == str(fetch_py):
            name = Path(command[2]).read_text(encoding="utf-8").strip().splitlines()[0]
            Image.new("RGB", (8, 8), "blue").save(front / f"1{name}1.png")
        if "--front_dir_path" in command:
            pdf_front = Path(command[command.index("--front_dir_path") + 1])
            pdf_fronts.append(sorted(path.name for path in pdf_front.iterdir() if path.suffix.lower() == ".png"))
            Path(command[command.index("--output_path") + 1]).write_bytes(b"%PDF-1.4\n")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def fake_upscale(src, dest, **kwargs):
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        written = []
        for image in Path(src).iterdir():
            if image.suffix.lower() == ".png":
                Image.new("RGB", (8, 8), "red").save(dest / image.name)
                written.append(image.name)
        return [
            {"output": str(dest / name), "model": "m", "reason": "t", "skipped": False}
            for name in written
        ]

    monkeypatch.setattr("card_upscaler.deck.subprocess.run", fake_run)
    monkeypatch.setattr("card_upscaler.deck.upscale_folder", fake_upscale)

    work = tmp_path / "work"
    first = tmp_path / "first.txt"
    first.write_text("Lightning Bolt\n", encoding="utf-8")
    second = tmp_path / "second.txt"
    second.write_text("Counterspell\n", encoding="utf-8")

    assert run_deck(str(first), tmp_path / "first.pdf", work=work) == 0
    assert pdf_fronts[-1] == ["1Lightning Bolt1.png"]
    assert (work / "front" / "1Lightning Bolt1.png").is_file()
    assert (front / "1Lightning Bolt1.png").is_file()
    assert (front / "9OldCard1.png").is_file()

    assert run_deck(str(second), tmp_path / "second.pdf", work=work) == 0
    assert pdf_fronts[-1] == ["1Counterspell1.png"]
    assert (work / "front" / "1Lightning Bolt1.png").is_file()
    assert (work / "front" / "1Counterspell1.png").is_file()
    assert (front / "1Lightning Bolt1.png").is_file()
    assert (front / "1Counterspell1.png").is_file()
    assert (front / "9OldCard1.png").is_file()
    assert "1Lightning Bolt1.png" not in pdf_fronts[-1]
    assert "9OldCard1.png" not in pdf_fronts[-1]


def test_mixed_sheet_keeps_a_back_only_when_it_has_a_double_sided_face(tmp_path):
    front = tmp_path / "front"
    double = tmp_path / "double"
    front.mkdir()
    double.mkdir()
    for index in range(1, 9):
        Image.new("RGB", (4, 4), "red").save(front / f"{index}Single{index}1.png")
    Image.new("RGB", (4, 4), "blue").save(front / "9Delver of Secrets1.png")
    Image.new("RGB", (4, 4), "green").save(double / "9Delver of Secrets1.png")

    # Pages are front, back, front, back. Sheet 1 is eight single-sided cards,
    # so its back has no card art. Sheet 2 holds the double-sided card.
    assert _kept_pdf_page_indexes(front, double, page_count=4) == [0, 2, 3]


def test_run_deck_honors_jobs_override(monkeypatch, tmp_path):
    root = _stub_silhouette(tmp_path)
    monkeypatch.setattr("card_upscaler.deck.submodule_root", lambda: root)
    monkeypatch.setattr("card_upscaler.deck.subprocess.run", _fake_subprocess(root, tmp_path / "out.pdf"))
    seen = {}

    def fake_upscale(src, dest, **kwargs):
        seen.update(kwargs)
        return [{"output": "x", "model": "m", "reason": "t", "skipped": False}]

    monkeypatch.setattr("card_upscaler.deck.upscale_folder", fake_upscale)
    deck = tmp_path / "deck.txt"
    deck.write_text("Bolt\n", encoding="utf-8")
    assert run_deck(str(deck), tmp_path / "out.pdf", jobs=4, work=tmp_path / "work") == 0
    assert seen["jobs"] == 4
    assert seen["quality"] == "max"


def _flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def _stub_silhouette(tmp_path: Path) -> Path:
    root = tmp_path / "silhouette"
    (root / "game" / "front").mkdir(parents=True)
    (root / "plugins" / "mtg").mkdir(parents=True)
    (root / "plugins" / "mtg" / "fetch.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    (root / "create_pdf.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    return root


def _fake_subprocess(root: Path, pdf: Path):
    fetch_py = root / "plugins" / "mtg" / "fetch.py"
    front = root / "game" / "front"

    def fake_run(command, **kwargs):
        if command[1] == str(fetch_py):
            Image.new("RGB", (8, 8)).save(front / "card.png")
        if "--output_path" in command:
            Path(command[command.index("--output_path") + 1]).write_bytes(b"%PDF-1.4\n")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    return fake_run
