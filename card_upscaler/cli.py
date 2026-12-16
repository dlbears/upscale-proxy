"""Command line for ``python -m card_upscaler`` and the ``card-upscaler`` script."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import card_upscaler.engine as engine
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            return _setup()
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
