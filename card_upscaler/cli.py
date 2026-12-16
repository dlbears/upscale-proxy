"""Command line for ``python -m card_upscaler`` and the ``card-upscaler`` script."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import card_upscaler.engine as engine
from card_upscaler.deck import DECK_FORMATS, DEFAULT_DECK_JOBS, run_deck
from card_upscaler.upscale import DEFAULT_DPI, upscale_folder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="card_upscaler",
        description=(
            "Upscale a folder of card images to print-ready 2976×4160 PNGs "
            "with 1200 DPI metadata."
        ),
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    upscale = subcommands.add_parser(
        "upscale",
        help="Upscale every image in a folder.",
    )
    upscale.add_argument("--input", required=True, type=Path, help="Folder of card images.")
    upscale.add_argument("--output", required=True, type=Path, help="Folder for PNG output.")
    upscale.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="DPI written into the PNG pHYs chunk (default: 1200). Pixel size stays 2976×4160.",
    )
    upscale.add_argument(
        "--quality",
        choices=("max", "fast"),
        default="max",
        help="max uses a whole-image tile. fast uses a 256 px tile. Default: max.",
    )
    upscale.add_argument(
        "--model",
        default=None,
        help=(
            "Override auto selection for every image. "
            "One of ultrasharp, high-fidelity, realesr-animevideov3, realesrgan-x4plus."
        ),
    )
    upscale.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Parallel processes. Default: one per CPU.",
    )
    upscale.add_argument(
        "--passes",
        type=int,
        default=1,
        help=(
            "1 = one inference (default). 2 = test-time augmentation, a real "
            "refinement at the same scale. Higher values are rejected."
        ),
    )
    upscale.add_argument(
        "--sidecar",
        type=Path,
        default=None,
        help="JSON or CSV metadata keyed by filename (set_code, released_at, optional model).",
    )
    upscale.add_argument(
        "--fast",
        action="store_true",
        help="Explicit speed flag. Same as --quality fast: smaller tiles, same models.",
    )

    subcommands.add_parser(
        "setup",
        help="Download the ncnn binary and model files into the user cache.",
    )

    deck = subcommands.add_parser(
        "deck",
        help="Fetch a deck, upscale it, and write a US Letter PDF.",
        description=(
            "Read a local deck list or an https URL, fetch the largest Scryfall "
            "PNGs with silhouette-card-maker plugins/mtg/fetch.py, upscale at "
            "quality max, and write a US Letter PDF. The sheet is letter / "
            "standard / borderless (template letter-standard-borderless-v2, "
            "3×3) with 4 registration marks at 1200 DPI."
        ),
    )
    deck.add_argument(
        "--deck",
        required=True,
        help="Deck list text file, or an https URL to a supported deck site.",
    )
    deck.add_argument("--output", required=True, type=Path, help="PDF to write.")
    deck.add_argument(
        "--format",
        default=None,
        choices=DECK_FORMATS,
        help=(
            "Deck list format passed to fetch.py. "
            "Default: detect from the file. An https URL always uses url."
        ),
    )
    deck.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=(
            f"Parallel upscale processes. Default: {DEFAULT_DECK_JOBS} "
            "(throughput peak on an M4 Max with 128 GB; 8 and above still run "
            "and get slower). Quality stays max."
        ),
    )
    deck.add_argument(
        "--work",
        type=Path,
        default=None,
        help=(
            "Directory for intermediate images. Default: a temporary directory "
            "removed after the PDF is written. With --prism, unmarked upscales "
            "stay in <work>/source and a later run with the same deck repaints "
            "from those files without fetching or upscaling."
        ),
    )
    deck.add_argument(
        "--prism",
        type=Path,
        default=None,
        help=(
            "PRISM JSON export. Paint its stripes into <work>/marked and leave "
            "the upscales in <work>/source. The same deck and --work later "
            "only repaints. Cards the file does not name are copied unmarked."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            return _setup()
        if args.command == "deck":
            return _deck(args)
        return _upscale(args)
    except (ValueError, RuntimeError, FileNotFoundError, OSError, engine.UnsupportedPlatform) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def console_main() -> None:
    raise SystemExit(main())


def _setup() -> int:
    fetched = engine.ensure_installed()
    location = engine.cache_dir()
    if fetched:
        print(f"Downloaded {len(fetched)} files into {location}")
    else:
        print(f"Already installed in {location}")
    return 0


def _deck(args: argparse.Namespace) -> int:
    return run_deck(
        args.deck,
        args.output,
        deck_format=args.format,
        jobs=args.jobs,
        work=args.work,
        prism=args.prism,
    )


def _upscale(args: argparse.Namespace) -> int:
    quality = "fast" if args.fast else args.quality
    results = upscale_folder(
        args.input,
        args.output,
        dpi=args.dpi,
        quality=quality,
        model=args.model,
        passes=args.passes,
        jobs=args.jobs,
        sidecar=args.sidecar,
    )
    if not results:
        print(f"No images found in {args.input}")
        return 0
    for item in results:
        skipped = " (AI skipped)" if item["skipped"] else ""
        print(f"{Path(item['output']).name}: {item['model']} ({item['reason']}){skipped}")
    print(f"Wrote {len(results)} PNG(s) to {args.output}")
    return 0
