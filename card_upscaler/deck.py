"""Fetch a deck, upscale every card, and write a US Letter proxy PDF.

The fetch and PDF steps are the silhouette-card-maker scripts, invoked the
way that project expects. This module does not import them.

Scryfall art comes from ``plugins/mtg/fetch.py``. That script requests
``version=png`` (and ``image_uris['png']`` for meld results), which is the
largest file Scryfall publishes. There is no flag to ask it for the small
preview, and this command does not add one.

The PDF is ``create_pdf.py`` with the flags that select a real layout:

* ``--paper_size letter --card_size standard`` without ``--borderless``
  selects the default variant, version 6, template ``letter-standard-v6``,
  4 columns by 2 rows. ``layouts.json`` records that as
  ``layouts.letter.standard.default``.
* ``--borderless`` would select version 2, template
  ``letter-standard-borderless-v2``, 3 columns by 3 rows. This command
  does not pass that flag.
* Mark count is not a layout version. ``--registration 4`` is
  ``Registration.FOUR`` (four corner marks). The script's default is 3.
* ``--ppi 1200`` is the print resolution. The script's default is 300.

``create_pdf.py`` writes a back page after every front page. With no card
back image those backs are blank unless a double-sided face is on the
sheet. ``--only_fronts`` cannot be combined with double-sided cards, so a
mixed deck is rendered to page images and the artless back pages are left
out of the PDF.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from card_upscaler.prism import PrismFile, load_prism, paint_directory
from card_upscaler.upscale import DEFAULT_DPI, IMAGE_SUFFIXES, upscale_folder

# Highest concurrency that still improves throughput on the machine this
# default was measured on: Apple M4 Max, 12 performance cores, 4 efficiency
# cores, 40-core GPU, 128 GB unified memory.
#
# Sixteen 745×1040 PNGs (Scryfall PNG size), ``--quality max`` and
# ``--model ultrasharp`` (the heavy automatic model, 32 MB of weights).
# Each Vulkan process peaked near 440 MB RSS, so memory does not bind:
# 16 processes were about 6.4 GB and all of them exited 0.
#
#   jobs  4: 53.7 s
#   jobs  6: 53.5 s
#   jobs  8: 62.1 s
#   jobs 12: 66.7 s
#   jobs 16: 78.1 s
#
# The single GPU saturates at 6 processes. 8 and above still run and get
# slower. 6 is the highest count on that plateau.
DEFAULT_DECK_JOBS = 6

PDF_PAPER_SIZE = "letter"
PDF_CARD_SIZE = "standard"
PDF_REGISTRATION = "4"
PDF_PPI = 1200
PDF_TEMPLATE = "letter-standard-v6"
# letter-standard-v6 is 4 columns by 2 rows.
PDF_CARDS_PER_SHEET = 8

DECK_FORMATS = (
    "archidekt",
    "cubecobra_csv",
    "deckstats",
    "dek",
    "moxfield",
    "mpcfill_xml",
    "mtga",
    "mtgo",
    "scryfall_json",
    "simple",
    "url",
)

_SECTIONS = {
    "about",
    "commander",
    "commander:",
    "companion",
    "companion:",
    "considering",
    "deck",
    "deck:",
    "main",
    "mainboard",
    "maybeboard",
    "maybeboard:",
    "sideboard",
    "sideboard:",
}

_ARCHIDEKT_RE = re.compile(r"^(\d+)x?\s+(.+?)\s+\((\w+)\)\s+([\w\-]+)")
_MOXFIELD_RE = re.compile(r"^(\d+)x?\s+(.+?)\s+\((\w+)\)\s+(\S+)")
_MTGA_RE = re.compile(r"^(\d+)x?\s+(.+?)\s+\((\w+)\)\s+(\d+)")
_MTGA_FALLBACK_RE = re.compile(r"^(\d+)x?\s+(.+)$")
_DECKSTATS_RE = re.compile(r"^(\d+)\s+(?:\[(\w+)?#([^\]]+)\]\s+)?(.+)$")
_QTY_RE = re.compile(r"^(\d+)x?\s+\S")
_FOIL_RE = re.compile(r"\*[A-Za-z]\*")


@dataclass(frozen=True)
class CardEntry:
    quantity: int
    name: str
    set_code: str = ""
    collector_number: str = ""


@dataclass(frozen=True)
class DeckSource:
    """A deck list the fetch script can consume."""

    location: str
    format: str
    cards: tuple[CardEntry, ...]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def submodule_root() -> Path:
    return repo_root() / "third_party" / "silhouette-card-maker"


def fetch_script() -> Path:
    return submodule_root() / "plugins" / "mtg" / "fetch.py"


def create_pdf_script() -> Path:
    return submodule_root() / "create_pdf.py"


def is_deck_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def resolve_deck(deck: str, deck_format: str | None = None) -> DeckSource:
    """Accept a local deck-list path or an http(s) URL."""
    if deck_format is not None and deck_format not in DECK_FORMATS:
        raise ValueError(
            f"unknown deck format {deck_format!r}. "
            f"Expected one of: {', '.join(DECK_FORMATS)}."
        )
    text_value = deck.strip()
    if is_deck_url(text_value):
        if deck_format not in (None, "url"):
            raise ValueError("an https deck URL uses the url format")
        return DeckSource(location=text_value, format="url", cards=())

    path = Path(text_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"deck list not found: {path}")
    text = _read_text(path)
    chosen = deck_format or detect_deck_format(text)
    if chosen == "url":
        raise ValueError("the url format is for an https deck URL, not a local file")
    cards = tuple(parse_deck_text(text, chosen))
    if not cards:
        raise ValueError(f"no cards found in {path} as {chosen}")
    return DeckSource(location=str(path.resolve()), format=chosen, cards=cards)


def detect_deck_format(text: str) -> str:
    """Pick the fetch.py format name for a local deck list."""
    stripped = text.lstrip("\ufeff").strip()
    if not stripped:
        raise ValueError("deck list is empty")
    if stripped[0] == "{":
        data = json.loads(stripped)
        if isinstance(data, dict) and "entries" in data:
            return "scryfall_json"
        raise ValueError("JSON deck list is not Scryfall deck-builder JSON (missing entries)")
    if stripped[0] == "<":
        if "<fronts>" in stripped or "<backs>" in stripped:
            return "mpcfill_xml"
        if "<Deck" in stripped or "<Cards" in stripped:
            return "dek"
        raise ValueError("unrecognized XML deck list")
    first = stripped.splitlines()[0].strip().lower()
    if "collector number" in first and "name" in first:
        return "cubecobra_csv"

    lines = _content_lines(stripped)
    cardish = [line for line in lines if line.lower() not in _SECTIONS and not line.startswith("//")]
    if not cardish:
        raise ValueError("deck list has no card lines")
    # Deckstats section markers (`//Main`) or `[SET#collector]` lines.
    if any(line.startswith("//") for line in lines) or any(re.search(r"\[\w*#", line) for line in cardish):
        return "deckstats"
    # Archidekt category tags `[Ramp]` or color marks `^Have,#37d67a^`.
    if any(re.search(r"\[[^\]]+\]", line) or re.search(r"\^[^^]*\^", line) for line in cardish):
        return "archidekt"

    if all(_MOXFIELD_RE.match(line) for line in cardish):
        if any(_FOIL_RE.search(line) for line in cardish):
            return "moxfield"
        collectors = []
        for line in cardish:
            match = _MOXFIELD_RE.match(line)
            collectors.append(match.group(4) if match else "")
        if any(not collector.isdigit() for collector in collectors):
            return "moxfield"
        return "mtga"
    if any(_MTGA_RE.match(line) for line in cardish):
        return "mtga"
    if all(_QTY_RE.match(line) for line in cardish):
        if any(re.match(r"^\d+x\s+", line) for line in cardish):
            return "mtga"
        return "mtgo"
    if all(not _QTY_RE.match(line) for line in cardish):
        return "simple"
    raise ValueError("could not detect the deck list format; pass --format")


def parse_deck_text(text: str, deck_format: str) -> list[CardEntry]:
    """Parse a local deck list into card entries.

    A URL is not parsed here. ``fetch.py`` with format ``url`` downloads it.
    """
    if deck_format not in DECK_FORMATS or deck_format == "url":
        raise ValueError(f"cannot parse deck format {deck_format!r}")
    if deck_format == "scryfall_json":
        return _parse_scryfall_json(text)
    if deck_format == "mpcfill_xml":
        return _parse_mpcfill_xml(text)
    if deck_format == "dek":
        return _parse_dek(text)
    if deck_format == "cubecobra_csv":
        return _parse_cubecobra_csv(text)
    parsers = {
        "archidekt": _parse_archidekt_line,
        "deckstats": _parse_deckstats_line,
        "moxfield": _parse_moxfield_line,
        "mtga": _parse_mtga_line,
        "mtgo": _parse_mtgo_line,
        "simple": _parse_simple_line,
    }
    cards: list[CardEntry] = []
    for line in _content_lines(text):
        if line.lower() in _SECTIONS or line.startswith("//"):
            continue
        parsed = parsers[deck_format](line)
        if parsed is not None:
            cards.append(parsed)
    return cards


def build_fetch_command(python: str, script: Path, source: DeckSource) -> list[str]:
    """``fetch.py DECK_PATH FORMAT``, which is the plugin's real CLI.

    For format ``url``, ``DECK_PATH`` is the URL itself. Otherwise it is a
    local file. The script writes Scryfall PNGs into ``game/front``.
    """
    return [python, str(script), source.location, source.format]


def build_pdf_command(
    python: str,
    script: Path,
    *,
    front: Path,
    back: Path,
    double_sided: Path,
    output: Path,
    only_fronts: bool = False,
    output_images: bool = False,
) -> list[str]:
    """Flags for US Letter, letter-standard-v6 (4×2), and 4 registration marks.

    Omitting ``--borderless`` is what selects the default layout. Passing it
    would select ``letter-standard-borderless-v2`` (3×3).

    ``only_fronts`` skips the blank back pages ``create_pdf.py`` inserts when
    ``game/back`` has no card-back image. Double-sided cards cannot use it.
    ``output_images`` writes one PNG per page so artless backs can be dropped
    before the PDF is assembled.
    """
    command = [
        python,
        str(script),
        "--front_dir_path",
        str(front),
        "--back_dir_path",
        str(back),
        "--double_sided_dir_path",
        str(double_sided),
        "--output_path",
        str(output),
        "--paper_size",
        PDF_PAPER_SIZE,
        "--card_size",
        PDF_CARD_SIZE,
        "--registration",
        PDF_REGISTRATION,
        "--ppi",
        str(PDF_PPI),
    ]
    if only_fronts:
        command.append("--only_fronts")
    if output_images:
        command.append("--output_images")
    return command


def run_deck(
    deck: str,
    output: Path,
    *,
    deck_format: str | None = None,
    jobs: int | None = None,
    work: Path | None = None,
    prism: Path | None = None,
) -> int:
    """Fetch, upscale at quality max, and write the PDF. Returns 0.

    ``prism`` is a PRISM JSON export. Upscaled cards stay in
    ``<work>/source`` and the painted copies go in ``<work>/marked``. A later
    run with the same deck and that source directory skips fetch and upscale
    and only repaints. The fetch folder is left alone on that path.
    """
    source = resolve_deck(deck, deck_format)
    output_path = Path(output).expanduser().resolve()
    if output_path.suffix.lower() != ".pdf":
        raise ValueError(f"output must be a .pdf path, got {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    worker_jobs = DEFAULT_DECK_JOBS if jobs is None else jobs
    if worker_jobs < 1:
        raise ValueError("--jobs must be at least 1")

    # Validate before fetch.py's image folders are cleared.
    prism_path, prism_file = _load_prism(prism)

    root = submodule_root()
    fetch_py = root / "plugins" / "mtg" / "fetch.py"
    pdf_py = root / "create_pdf.py"
    _require_script(fetch_py)
    _require_script(pdf_py)

    front_src = root / "game" / "front"
    double_src = root / "game" / "double_sided"

    cleanup = False
    if work is None:
        work_dir = Path(tempfile.mkdtemp(prefix="card-upscaler-deck-"))
        cleanup = True
    else:
        work_dir = Path(work).expanduser().resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

    succeeded = False
    marked = 0
    reused = False
    try:
        # game/back is the project's shared card back. Leave whatever image
        # is already there; an empty directory means fronts only.
        back_src = root / "game" / "back"
        back_src.mkdir(parents=True, exist_ok=True)
        if prism_file is not None:
            front_out, double_out, marked, reused = _prism_sheets(
                work_dir,
                source,
                prism_file,
                root,
                fetch_py,
                front_src,
                double_src,
                worker_jobs,
            )
        else:
            front_cache = work_dir / "front"
            double_cache = work_dir / "double_sided"
            current_front, current_double = _fetch_and_upscale(
                root,
                fetch_py,
                source,
                front_src,
                double_src,
                front_cache,
                double_cache,
                worker_jobs,
                work_dir,
            )
            # PDF inputs are a staging copy. The upscale cache keeps earlier decks.
            front_out = work_dir / "pdf" / "front"
            double_out = work_dir / "pdf" / "double_sided"
            _stage_named_images(front_cache, front_out, current_front)
            _stage_named_images(double_cache, double_out, current_double)

        write_proxy_pdf(
            pdf_py,
            front=front_out,
            back=back_src,
            double_sided=double_out,
            output=output_path,
            work_dir=work_dir,
            cwd=root,
        )
        succeeded = True
    finally:
        if cleanup and succeeded:
            shutil.rmtree(work_dir, ignore_errors=True)
        elif cleanup and not succeeded:
            print(f"left intermediate images in {work_dir}", file=sys.stderr)

    prism_note = ""
    if prism_file is not None and prism_path is not None:
        how = "repainted from cached upscales" if reused else "upscaled, then marked"
        prism_note = f", prism {prism_path.name} ({marked} marked, {how})"
    print(
        f"Wrote {output_path} "
        f"(letter / standard / {PDF_TEMPLATE}, registration {PDF_REGISTRATION}, "
        f"{PDF_PPI} DPI, quality max, jobs {worker_jobs}{prism_note})"
    )
    return 0


def _load_prism(prism: Path | None) -> tuple[Path | None, PrismFile | None]:
    if prism is None:
        return None, None
    prism_path = Path(prism).expanduser()
    if not prism_path.is_file():
        raise FileNotFoundError(f"PRISM file not found: {prism_path}")
    return prism_path, load_prism(prism_path)


def _prism_sheets(
    work_dir: Path,
    deck_source: DeckSource,
    prism_file: PrismFile,
    root: Path,
    fetch_py: Path,
    front_src: Path,
    double_src: Path,
    jobs: int,
) -> tuple[Path, Path, int, bool]:
    """Return the marked front dir, marked double-sided dir, paint count, and whether sources were reused.

    Unmarked upscales live in ``work/source``. Painted images live in
    ``work/marked`` and are what ``create_pdf.py`` reads. A matching
    ``work/source/deck.json`` plus front images means this deck was already
    upscaled, so fetch and upscale are skipped and the marks are painted again
    from those files.
    """
    source_root = work_dir / "source"
    source_front = source_root / "front"
    source_double = source_root / "double_sided"
    marked_front = work_dir / "marked" / "front"
    marked_double = work_dir / "marked" / "double_sided"
    stamp = _deck_stamp(deck_source)
    reused = _source_cache_ready(source_root, stamp)
    if reused:
        print(f"Reusing upscaled sources in {source_front}")
        current_front, current_double = _cached_deck_images(source_root)
    else:
        current_front, current_double = _fetch_and_upscale(
            root,
            fetch_py,
            deck_source,
            front_src,
            double_src,
            source_front,
            source_double,
            jobs,
            work_dir,
        )
        stamp["front"] = current_front
        stamp["double_sided"] = current_double
        _write_stamp(source_root / "deck.json", stamp)
        print(f"Upscaled sources in {source_front}")
    # Paint only this deck. Earlier upscales stay in source/.
    staged_front = work_dir / "current" / "front"
    staged_double = work_dir / "current" / "double_sided"
    _stage_named_images(source_front, staged_front, current_front)
    _stage_named_images(source_double, staged_double, current_double)
    painted = paint_directory(staged_front, marked_front, prism_file)
    painted += paint_directory(staged_double, marked_double, prism_file)
    print(f"Marked images in {marked_front}")
    return marked_front, marked_double, painted, reused


def _fetch_and_upscale(
    root: Path,
    fetch_py: Path,
    deck_source: DeckSource,
    front_src: Path,
    double_src: Path,
    front_dest: Path,
    double_dest: Path,
    jobs: int,
    work_dir: Path,
) -> tuple[list[str], list[str]]:
    """Fetch this deck, upscale it into the cache, and keep earlier images.

    ``fetch.py`` always writes ``game/front``. Earlier fetches are moved aside
    first so this run's files are only the supplied deck, then restored so the
    original-image cache is not deleted. Upscaled extras stay in ``front_dest``.
    """
    stash_front = work_dir / "fetch_stash" / "front"
    stash_double = work_dir / "fetch_stash" / "double_sided"
    # A previous crash may have left originals in the stash.
    _restore_images(stash_front, front_src)
    _restore_images(stash_double, double_src)
    _stash_images(front_src, stash_front)
    _stash_images(double_src, stash_double)
    try:
        _run(build_fetch_command(sys.executable, fetch_py, deck_source), root)
        if not _image_files(front_src):
            raise RuntimeError(
                f"fetch wrote no card images to {front_src}. "
                "The deck list may be private, empty, or in a different format."
            )
        current_front = [path.name for path in _image_files(front_src)]
        current_double = [path.name for path in _image_files(double_src)]
        _upscale_dir(front_src, front_dest, jobs)
        if current_double:
            _upscale_dir(double_src, double_dest, jobs)
        else:
            double_dest.mkdir(parents=True, exist_ok=True)
        return current_front, current_double
    finally:
        _restore_images(stash_front, front_src)
        _restore_images(stash_double, double_src)


def _deck_stamp(deck_source: DeckSource) -> dict[str, object]:
    """Identity of the deck whose upscales are cached.

    A local list includes a content hash, so editing the file fetches again.
    A URL is the URL itself.
    """
    stamp: dict[str, object] = {"format": deck_source.format, "location": deck_source.location}
    if deck_source.format != "url":
        stamp["sha256"] = hashlib.sha256(Path(deck_source.location).read_bytes()).hexdigest()
    return stamp


def _stamp_identity(stamp: dict[str, object]) -> dict[str, object]:
    return {key: stamp[key] for key in ("format", "location", "sha256") if key in stamp}


def _source_cache_ready(source_root: Path, stamp: dict[str, object]) -> bool:
    stamp_path = source_root / "deck.json"
    if not stamp_path.is_file() or not _image_files(source_root / "front"):
        return False
    try:
        saved = json.loads(stamp_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if not isinstance(saved, dict) or _stamp_identity(saved) != _stamp_identity(stamp):
        return False
    front_names, double_names = _names_from_stamp(saved, source_root)
    return all((source_root / "front" / name).is_file() for name in front_names) and all(
        (source_root / "double_sided" / name).is_file() for name in double_names
    )


def _cached_deck_images(source_root: Path) -> tuple[list[str], list[str]]:
    stamp_path = source_root / "deck.json"
    try:
        saved = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    return _names_from_stamp(saved, source_root)


def _names_from_stamp(saved: dict, source_root: Path) -> tuple[list[str], list[str]]:
    """Filenames that belong to the cached deck.

    Older caches recorded only the deck identity. Those runs cleared the
    source folders, so every remaining image is part of that deck.
    """
    if isinstance(saved.get("front"), list):
        front = [str(name) for name in saved["front"]]
        double = [str(name) for name in saved.get("double_sided") or []]
        return front, double
    return (
        [path.name for path in _image_files(source_root / "front")],
        [path.name for path in _image_files(source_root / "double_sided")],
    )


def _write_stamp(path: Path, stamp: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _upscale_dir(source: Path, dest: Path, jobs: int) -> None:
    results = upscale_folder(
        source,
        dest,
        dpi=DEFAULT_DPI,
        quality="max",
        model=None,
        passes=1,
        jobs=jobs,
    )
    if not results:
        raise RuntimeError(f"no images to upscale in {source}")
    print(f"Upscaled {len(results)} image(s) to {dest}")


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        env=_subprocess_env(),
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.stdout:
        print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n")
    if completed.stderr:
        print(completed.stderr, end="" if completed.stderr.endswith("\n") else "\n", file=sys.stderr)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        message = f"command failed ({completed.returncode}): {command[1]}"
        if detail:
            message = f"{message}\n{detail}"
        raise RuntimeError(message)
    return completed


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    # create_pdf.py draws registration marks with matplotlib.
    env.setdefault("MPLBACKEND", "Agg")
    root = str(submodule_root())
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root if not previous else root + os.pathsep + previous
    return env


def _require_script(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"missing {path}. Run `git submodule update --init` in the upscale-proxy checkout."
        )


def _clear_images(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            path.unlink()


def _stash_images(folder: Path, stash: Path) -> None:
    """Move cached originals out of a fetch directory without deleting them."""
    folder.mkdir(parents=True, exist_ok=True)
    stash.mkdir(parents=True, exist_ok=True)
    for path in _image_files(folder):
        target = stash / path.name
        if target.exists():
            target.unlink()
        path.replace(target)


def _restore_images(stash: Path, folder: Path) -> None:
    """Put stashed originals back. A name this fetch wrote stays the new file."""
    folder.mkdir(parents=True, exist_ok=True)
    if not stash.is_dir():
        return
    for path in _image_files(stash):
        dest = folder / path.name
        if dest.exists():
            path.unlink()
        else:
            path.replace(dest)


def _stage_named_images(source: Path, dest: Path, names: list[str]) -> None:
    """Copy this deck's images into a PDF input folder. ``source`` is the cache."""
    dest.mkdir(parents=True, exist_ok=True)
    _clear_images(dest)
    for name in names:
        src = source / name
        if src.is_file():
            shutil.copy2(src, dest / name)


def _pdf_only_fronts(double_sided: Path, back: Path) -> bool:
    """True when every other page would otherwise be a blank card back."""
    if _image_files(double_sided):
        return False
    return not _image_files(back)


def write_proxy_pdf(
    script: Path,
    *,
    front: Path,
    back: Path,
    double_sided: Path,
    output: Path,
    work_dir: Path,
    cwd: Path,
) -> None:
    """Write the letter PDF, omitting back pages that have no card art.

    A shared back image fills every back page, so those pages stay. With no
    back image and no double-sided cards, ``--only_fronts`` skips backs.
    With double-sided cards, ``create_pdf.py`` still emits a back after every
    front; backs whose sheet has no double-sided face are left out.
    """
    only_fronts = _pdf_only_fronts(double_sided, back)
    drop_blank_backs = (
        not only_fronts and bool(_image_files(double_sided)) and not _image_files(back)
    )
    if not drop_blank_backs:
        command = build_pdf_command(
            sys.executable,
            script,
            front=front,
            back=back,
            double_sided=double_sided,
            output=output,
            only_fronts=only_fronts,
        )
        _run(command, cwd)
        if not output.is_file():
            raise RuntimeError(f"create_pdf.py did not write {output}")
        return

    pages_dir = work_dir / "pdf_pages"
    if pages_dir.exists():
        shutil.rmtree(pages_dir)
    pages_dir.mkdir(parents=True)
    command = build_pdf_command(
        sys.executable,
        script,
        front=front,
        back=back,
        double_sided=double_sided,
        output=pages_dir,
        output_images=True,
    )
    _run(command, cwd)
    _assemble_pdf_without_blank_backs(pages_dir, front, double_sided, output)
    if not output.is_file():
        raise RuntimeError(f"create_pdf.py did not write {output}")


def _assemble_pdf_without_blank_backs(
    pages_dir: Path,
    front: Path,
    double_sided: Path,
    output: Path,
) -> None:
    from PIL import Image

    pages = _page_images(pages_dir)
    keep = _kept_pdf_page_indexes(front, double_sided, page_count=len(pages))
    if not keep:
        raise RuntimeError(f"create_pdf.py wrote no page images to {pages_dir}")
    # Letter pages at 1200 PPI are larger than Pillow's default pixel limit.
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    opened: list[Image.Image] = []
    try:
        opened = [Image.open(pages[index]) for index in keep]
        for image in opened:
            image.load()
        output.parent.mkdir(parents=True, exist_ok=True)
        opened[0].save(
            output,
            format="PDF",
            save_all=True,
            append_images=opened[1:],
            resolution=PDF_PPI,
            quality=100,
        )
    finally:
        for image in opened:
            image.close()
        Image.MAX_IMAGE_PIXELS = previous_limit


def _page_images(pages_dir: Path) -> list[Path]:
    pages = []
    for path in pages_dir.glob("page*.png"):
        suffix = path.stem[4:]
        if suffix.isdigit():
            pages.append((int(suffix), path))
    pages.sort()
    return [path for _, path in pages]


def _kept_pdf_page_indexes(front: Path, double_sided: Path, *, page_count: int) -> list[int]:
    """Page indexes to keep from a duplex render: fronts, plus backs with a face."""
    keep_backs = _sheets_with_double_sided_backs(front, double_sided)
    expected = 2 * len(keep_backs)
    if page_count != expected:
        raise RuntimeError(
            f"create_pdf.py wrote {page_count} page image(s), expected {expected} "
            "front and back pages"
        )
    kept: list[int] = []
    for sheet, keep_back in enumerate(keep_backs):
        kept.append(sheet * 2)
        if keep_back:
            kept.append(sheet * 2 + 1)
    return kept


def _sheets_with_double_sided_backs(front: Path, double_sided: Path) -> list[bool]:
    """Whether each letter sheet's back page contains a double-sided face.

    ``create_pdf.py`` lays out single-sided cards first, then double-sided
    cards, both in natural sort order, eight cards to a letter sheet.
    """
    order = _pdf_card_order(front, double_sided)
    double_stems = {path.stem for path in _image_files(double_sided)}
    sheets: list[bool] = []
    for start in range(0, len(order), PDF_CARDS_PER_SHEET):
        sheet = order[start : start + PDF_CARDS_PER_SHEET]
        sheets.append(any(Path(name).stem in double_stems for name in sheet))
    return sheets


def _pdf_card_order(front: Path, double_sided: Path) -> list[str]:
    double_stems = {path.stem for path in _image_files(double_sided)}
    fronts = [path.name for path in _image_files(front)]
    singles = [name for name in fronts if Path(name).stem not in double_stems]
    doubles = [name for name in fronts if Path(name).stem in double_stems]
    return _natsorted(singles) + _natsorted(doubles)


def _natsorted(names: list[str]) -> list[str]:
    try:
        from natsort import natsorted
    except ImportError:
        return sorted(names)
    return list(natsorted(names))


def _image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return [
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_SUFFIXES
    ]


def _content_lines(text: str) -> list[str]:
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def _entry(quantity: int, name: str, set_code: str = "", collector: str = "") -> CardEntry | None:
    name = name.strip()
    if quantity < 1 or not name:
        return None
    return CardEntry(quantity, name, set_code.strip(), str(collector).strip())


def _parse_simple_line(line: str) -> CardEntry | None:
    return _entry(1, line)


def _parse_mtgo_line(line: str) -> CardEntry | None:
    parts = line.split(" ", 1)
    if len(parts) != 2 or not parts[0].isdigit():
        return None
    return _entry(int(parts[0]), parts[1])


def _parse_mtga_line(line: str) -> CardEntry | None:
    match = _MTGA_RE.match(line)
    if match:
        return _entry(int(match.group(1)), match.group(2), match.group(3), match.group(4))
    fallback = _MTGA_FALLBACK_RE.match(line)
    if not fallback:
        return None
    return _entry(int(fallback.group(1)), fallback.group(2))


def _parse_moxfield_line(line: str) -> CardEntry | None:
    match = _MOXFIELD_RE.match(line)
    if not match:
        return None
    collector = re.sub(r"\s+\*[A-Za-z]\*$", "", match.group(4).strip())
    return _entry(int(match.group(1)), match.group(2), match.group(3), collector)


def _parse_archidekt_line(line: str) -> CardEntry | None:
    match = _ARCHIDEKT_RE.match(line)
    if not match:
        return None
    return _entry(int(match.group(1)), match.group(2), match.group(3), match.group(4))


def _parse_deckstats_line(line: str) -> CardEntry | None:
    match = _DECKSTATS_RE.match(line)
    if not match:
        return None
    name = re.sub(r"\s*#!.*$", "", match.group(4).strip())
    return _entry(int(match.group(1)), name, match.group(2) or "", match.group(3) or "")


def _parse_scryfall_json(text: str) -> list[CardEntry]:
    data = json.loads(text)
    cards: list[CardEntry] = []
    entries = data.get("entries") or {}
    if not isinstance(entries, dict):
        return cards
    for group in entries.values():
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, dict):
                continue
            digest = item.get("card_digest") or {}
            if not isinstance(digest, dict):
                continue
            parsed = _entry(
                int(item.get("count") or 1),
                str(digest.get("name") or ""),
                str(digest.get("set") or ""),
                str(digest.get("collector_number") or ""),
            )
            if parsed is not None:
                cards.append(parsed)
    return cards


def _parse_dek(text: str) -> list[CardEntry]:
    root = ET.fromstring(text.strip())
    cards: list[CardEntry] = []
    for card in root.iter("Cards"):
        parsed = _entry(int(card.get("Quantity") or 0), card.get("Name") or "")
        if parsed is not None:
            cards.append(parsed)
    return cards


def _parse_mpcfill_xml(text: str) -> list[CardEntry]:
    root = ET.fromstring(text.strip())
    fronts = root.find("fronts")
    if fronts is None:
        return []
    cards: list[CardEntry] = []
    for card in fronts.findall("card"):
        raw_name = (card.findtext("name") or "").strip()
        name = raw_name.rsplit(".", 1)[0] if "." in raw_name else raw_name
        slots = card.findtext("slots") or ""
        quantity = len([part for part in slots.split(",") if part.strip()]) or 1
        parsed = _entry(quantity, name)
        if parsed is not None:
            cards.append(parsed)
    return cards


def _parse_cubecobra_csv(text: str) -> list[CardEntry]:
    reader = csv.DictReader(io.StringIO(text))
    counts: dict[tuple[str, str, str], int] = {}
    for row in reader:
        name = (row.get("name") or "").strip()
        set_code = (row.get("Set") or "").strip()
        collector = (row.get("Collector Number") or "").strip()
        if not name:
            continue
        key = (name, set_code, collector)
        counts[key] = counts.get(key, 0) + 1
    return [CardEntry(quantity, name, set_code, collector) for (name, set_code, collector), quantity in counts.items()]


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if b"\x00" in raw:
        raise ValueError(
            f"{path} looks like UTF-16 without a BOM. Save the deck list as UTF-8."
        )
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not valid UTF-8. Save the deck list as UTF-8.") from exc
