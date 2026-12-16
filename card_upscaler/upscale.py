"""Turn a folder of card images into print-sized PNGs."""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

import card_upscaler.engine as engine
from card_upscaler.auto import explain_choice, load_sidecar, row_for

# A Magic / Pokémon card is 63 mm × 88 mm. At 1200 DPI that is 2.48 in ×
# 3.4667 in. 2976 × 4160 is that canvas: width is 63 mm at 1200 DPI, and
# height is exactly 4× a 1040 px Scryfall PNG (88 mm would round to 4157).
CARD_WIDTH_PX = 2976
CARD_HEIGHT_PX = 4160
DEFAULT_DPI = 1200

# Relative difference from 2976:4160 that still counts as a standard card.
# Wider gaps are letterboxed so the art is not cropped.
ASPECT_MATCH_TOLERANCE = 0.015
# A landscape image this close to the card lying on its side is rotated.
SIDEWAYS_TOLERANCE = 0.10

IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".tif", ".tiff", ".bmp"}
)
LOSSY_SUFFIXES = frozenset({".jpg", ".jpeg", ".jfif", ".webp"})
ENGINE_DIRECT_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
# Modes Pillow can write back to PNG without a conversion. Used only when
# the source is already the exact canvas and the model is skipped.
PRESERVE_MODES = frozenset(
    {"1", "L", "P", "RGB", "RGBA", "LA", "I", "I;16", "I;16B", "I;16L"}
)


@dataclass(frozen=True)
class Job:
    source: str
    output: str
    model_id: str
    reason: str
    dpi: int
    quality: str
    passes: int


def normalize_passes(passes: int) -> int:
    """1 is a single inference. 2 enables the binary's TTA refinement.

    A third pass would run the 4× model again and change the scale. That is
    not a refinement, so it is rejected.
    """
    if passes in (1, 2):
        return passes
    raise ValueError(
        "--passes accepts 1 (one inference) or 2 (test-time augmentation, "
        "a real refinement at the same 4× scale). Another pass would upscale "
        "again instead of refining the image."
    )


def should_skip_model(suffix: str, width: int, height: int) -> bool:
    """Skip the network only for a lossless image that is already print-sized."""
    if suffix.lower() in LOSSY_SUFFIXES:
        return False
    return width >= CARD_WIDTH_PX and height >= CARD_HEIGHT_PX


def orient_portrait(image: Image.Image) -> tuple[Image.Image, bool]:
    """Rotate a sideways standard card upright. Returns (image, rotated)."""
    width, height = image.size
    if width <= height or height == 0:
        return image, False
    target = CARD_HEIGHT_PX / CARD_WIDTH_PX
    got = width / height
    if abs(got - target) / target > SIDEWAYS_TOLERANCE:
        return image, False
    return image.transpose(Image.Transpose.ROTATE_90), True


def fit_to_card(image: Image.Image) -> Image.Image:
    """Fit onto 2976×4160. Matching aspect is resized; anything else is letterboxed.

    Never crops. Letterbox bars are black.
    """
    rgb = _to_rgb(image)
    width, height = rgb.size
    if (width, height) == (CARD_WIDTH_PX, CARD_HEIGHT_PX):
        return rgb
    target_aspect = CARD_WIDTH_PX / CARD_HEIGHT_PX
    aspect = width / height if height else target_aspect
    if height and abs(aspect - target_aspect) / target_aspect <= ASPECT_MATCH_TOLERANCE:
        return rgb.resize((CARD_WIDTH_PX, CARD_HEIGHT_PX), Image.Resampling.LANCZOS)
    scale = min(CARD_WIDTH_PX / width, CARD_HEIGHT_PX / height)
    fitted_w = max(1, round(width * scale))
    fitted_h = max(1, round(height * scale))
    fitted = rgb.resize((fitted_w, fitted_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (CARD_WIDTH_PX, CARD_HEIGHT_PX), (0, 0, 0))
    left = (CARD_WIDTH_PX - fitted_w) // 2
    top = (CARD_HEIGHT_PX - fitted_h) // 2
    canvas.paste(fitted, (left, top))
    return canvas


def output_filename(source: Path) -> str:
    """Keep the original stem and write a PNG."""
    return source.stem + ".png"


def upscale_folder(
    input_dir: Path,
    output_dir: Path,
    *,
    dpi: int = DEFAULT_DPI,
    quality: str = "max",
    model: str | None = None,
    passes: int = 1,
    jobs: int | None = None,
    sidecar: Path | None = None,
    runner=None,
) -> list[dict]:
    """Upscale every image in ``input_dir`` into ``output_dir``.

    ``runner`` replaces the ncnn subprocess. Tests use it; the CLI does not.
    When ``runner`` is omitted, a missing engine is downloaded only if at
    least one image actually needs the model.
    """
    source_dir = Path(input_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"input folder not found: {source_dir}")
    if dpi <= 0:
        raise ValueError("--dpi must be a positive integer")
    passes = normalize_passes(passes)
    if quality not in {"max", "fast"}:
        raise ValueError("--quality must be max or fast")
    worker_count = _resolve_jobs(jobs)
    images = list_images(source_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rows = load_sidecar(sidecar) if sidecar else {}
    planned = _plan(images, destination, rows, model, dpi, quality, passes)
    if not planned:
        return []
    if runner is None and any(_needs_model(Path(job.source)) for job in planned):
        engine.ensure_installed()
    if runner is not None or worker_count == 1:
        results, errors = _run_sequential(planned, runner)
    else:
        results, errors = _run_pool(planned, worker_count)
    if errors:
        finished = f" ({len(results)} image(s) were written)" if results else ""
        raise RuntimeError("upscale failed" + finished + ":\n" + "\n".join(errors))
    results.sort(key=lambda item: item["output"])
    return results


def list_images(folder: Path) -> list[Path]:
    found = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() in IMAGE_SUFFIXES:
            found.append(path)
    _reject_name_collisions(found)
    return found


def process_job(job: Job, runner=None) -> dict:
    """Upscale one planned image. Top-level so process pools can call it."""
    return _run_one(job, runner)


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        try:
            transposed = ImageOps.exif_transpose(image)
        except (OSError, ValueError):
            transposed = image
        if transposed is None:
            transposed = image
        return transposed.copy()


def save_png(image: Image.Image, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", dpi=(int(dpi), int(dpi)))


def _plan(images, destination, rows, cli_model, dpi, quality, passes) -> list[Job]:
    jobs: list[Job] = []
    for source in images:
        meta = row_for(rows, source.name)
        model_id, reason = explain_choice(
            cli_model=cli_model,
            sidecar_model=meta.get("model"),
            set_code=meta.get("set_code"),
            released_at=meta.get("released_at"),
            file_size=source.stat().st_size,
        )
        jobs.append(
            Job(
                source=str(source),
                output=str(destination / output_filename(source)),
                model_id=model_id,
                reason=reason,
                dpi=dpi,
                quality=quality,
                passes=passes,
            )
        )
    return jobs


def _needs_model(path: Path) -> bool:
    image = load_image(path)
    oriented, _rotated = orient_portrait(image)
    return not should_skip_model(path.suffix, oriented.width, oriented.height)


def _run_sequential(jobs: list[Job], runner) -> tuple[list[dict], list[str]]:
    results: list[dict] = []
    errors: list[str] = []
    for job in jobs:
        try:
            results.append(_run_one(job, runner))
        except Exception as exc:
            errors.append(f"{Path(job.source).name}: {exc}")
    return results, errors


def _run_pool(jobs: list[Job], worker_count: int) -> tuple[list[dict], list[str]]:
    results: list[dict] = []
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        futures = {pool.submit(process_job, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append(f"{Path(job.source).name}: {exc}")
    return results, errors


def _run_one(job: Job, runner) -> dict:
    source = Path(job.source)
    output = Path(job.output)
    image = load_image(source)
    oriented, rotated = orient_portrait(image)
    if should_skip_model(source.suffix, oriented.width, oriented.height):
        if oriented.size == (CARD_WIDTH_PX, CARD_HEIGHT_PX) and oriented.mode in PRESERVE_MODES:
            final = oriented
        else:
            final = fit_to_card(oriented)
        save_png(final, output, job.dpi)
        return _result(job, skipped=True)
    run = runner or engine.run_realesrgan
    with tempfile.TemporaryDirectory(prefix="card-upscaler-") as tmp:
        temp_dir = Path(tmp)
        engine_input = _engine_input(oriented, source, temp_dir, rotated)
        with Image.open(engine_input) as probe:
            width, height = probe.size
        raw_output = temp_dir / "upscaled.png"
        run(
            engine_input,
            raw_output,
            model_id=job.model_id,
            tile=engine.tile_size(width, height, job.quality),
            tta=job.passes == 2,
        )
        upscaled = load_image(raw_output)
    save_png(fit_to_card(upscaled), output, job.dpi)
    return _result(job, skipped=False)


def _engine_input(image: Image.Image, source: Path, temp_dir: Path, rotated: bool) -> Path:
    if not rotated and source.suffix.lower() in ENGINE_DIRECT_SUFFIXES:
        return source
    dest = temp_dir / (source.stem + ".png")
    frame = image if image.mode in {"RGB", "RGBA"} else _to_rgb(image)
    frame.save(dest, format="PNG")
    return dest


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (0, 0, 0))
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def _result(job: Job, *, skipped: bool) -> dict:
    return {
        "source": job.source,
        "output": job.output,
        "model": job.model_id,
        "reason": job.reason,
        "skipped": skipped,
    }


def _resolve_jobs(jobs: int | None) -> int:
    if jobs is None:
        jobs = os.cpu_count() or 1
    if jobs < 1:
        raise ValueError("--jobs must be at least 1")
    return jobs


def _reject_name_collisions(images: list[Path]) -> None:
    seen: dict[str, Path] = {}
    for path in images:
        name = output_filename(path)
        if name in seen:
            raise ValueError(
                f"{path.name} and {seen[name].name} would both write {name}"
            )
        seen[name] = path
