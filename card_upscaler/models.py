"""Model registry, aliases, and the upstream files each model needs.

Canonical ids are what the CLI resolves to and what ``-n`` passes to
realesrgan-ncnn-vulkan. AnimeVideo v3 is the exception: the binary appends
``-x{scale}`` to that name, so the files on disk are
``realesr-animevideov3-x4.param`` and ``.bin``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ULTRASHARP_4X = "ultrasharp-4x"
HIGH_FIDELITY_4X = "high-fidelity-4x"
ANIMEVIDEO_V3 = "realesr-animevideov3"
REALESRGAN_X4PLUS = "realesrgan-x4plus"

RELEASE_BASE = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
)
# One macOS zip is published for that release. Both Apple Silicon and Intel
# use it. Cardwright documents the build as a universal binary.
ENGINE_ZIPS = {
    "macos-arm64": "realesrgan-ncnn-vulkan-20220424-macos.zip",
    "macos-x64": "realesrgan-ncnn-vulkan-20220424-macos.zip",
    "linux-x64": "realesrgan-ncnn-vulkan-20220424-ubuntu.zip",
    "windows": "realesrgan-ncnn-vulkan-20220424-windows.zip",
}

UPSCAYL_RAW = (
    "https://raw.githubusercontent.com/upscayl/upscayl/main/resources/models/"
)

# Shipped inside the official Real-ESRGAN release zip (BSD-3-Clause).
OFFICIAL_MODEL_FILES = (
    "realesrgan-x4plus.bin",
    "realesrgan-x4plus.param",
    "realesr-animevideov3-x4.bin",
    "realesr-animevideov3-x4.param",
)

# Published by Upscayl under the names the ncnn binary loads with ``-n``.
COMMUNITY_MODEL_IDS = (ULTRASHARP_4X, HIGH_FIDELITY_4X)

BINARY_NAMES = frozenset(
    {"realesrgan-ncnn-vulkan", "realesrgan-ncnn-vulkan.exe", "vcomp140.dll"}
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    ncnn_name: str
    scale: int
    label: str
    description: str
    license_name: str


MODELS: dict[str, ModelSpec] = {
    ANIMEVIDEO_V3: ModelSpec(
        model_id=ANIMEVIDEO_V3,
        ncnn_name=ANIMEVIDEO_V3,
        scale=4,
        label="AnimeVideo v3 x4",
        description="Older paper scans. Real-ESRGAN's anime video model.",
        license_name="BSD-3-Clause",
    ),
    ULTRASHARP_4X: ModelSpec(
        model_id=ULTRASHARP_4X,
        ncnn_name=ULTRASHARP_4X,
        scale=4,
        label="4x-UltraSharp",
        description="Default for modern illustrated and digital cards (Kim2091).",
        license_name="non-commercial (Upscayl / Kim2091)",
    ),
    HIGH_FIDELITY_4X: ModelSpec(
        model_id=HIGH_FIDELITY_4X,
        ncnn_name=HIGH_FIDELITY_4X,
        scale=4,
        label="High Fidelity x4",
        description="Manual alternative. Upscayl's High Fidelity model (4x-NMKD-Superscale family).",
        license_name="non-commercial (Upscayl)",
    ),
    REALESRGAN_X4PLUS: ModelSpec(
        model_id=REALESRGAN_X4PLUS,
        ncnn_name=REALESRGAN_X4PLUS,
        scale=4,
        label="Real-ESRGAN x4+",
        description="Photorealistic sets (faces and hands).",
        license_name="BSD-3-Clause",
    ),
}

_ALIASES = {
    "ultrasharp": ULTRASHARP_4X,
    "ultra-sharp": ULTRASHARP_4X,
    "4x-ultrasharp": ULTRASHARP_4X,
    "high-fidelity": HIGH_FIDELITY_4X,
    "highfidelity": HIGH_FIDELITY_4X,
    "nmkd": HIGH_FIDELITY_4X,
    "nmkd-superscale": HIGH_FIDELITY_4X,
    "4x-nmkd-superscale": HIGH_FIDELITY_4X,
    "realesrgan": REALESRGAN_X4PLUS,
    "realesrgan-x4+": REALESRGAN_X4PLUS,
    "animevideov3": ANIMEVIDEO_V3,
    "anime-video-v3": ANIMEVIDEO_V3,
    "anime": ANIMEVIDEO_V3,
}


def engine_zip_name(platform_key: str) -> str:
    try:
        return ENGINE_ZIPS[platform_key]
    except KeyError as exc:
        known = ", ".join(sorted(ENGINE_ZIPS))
        raise KeyError(f"unknown platform {platform_key!r}; expected one of {known}") from exc


def _alias_key(name: str) -> str:
    return re.sub(r"[\s_]+", "-", name.strip().lower())


def resolve_model_id(name: str) -> str:
    """Map a CLI or sidecar model name to a canonical id.

    ``auto`` is not a model. Callers treat it as "no override" before this.
    Lite weights are not aliases: quality mode never substitutes them.
    """
    key = _alias_key(name)
    if key in MODELS:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    known = ", ".join(sorted(MODELS))
    raise ValueError(
        f"unknown model {name!r}. Choose one of: {known}. "
        "Short names such as ultrasharp, high-fidelity, and animevideov3 also work."
    )


def get_model(model_id: str) -> ModelSpec:
    resolved = resolve_model_id(model_id)
    return MODELS[resolved]
