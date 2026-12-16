"""Paint PRISM stripes onto the card images a deck PDF is built from.

PRISM (https://prismmtg.com) stores one entry per card name under
``prism.cards``. Each entry's ``stripes`` are the marks the site would
draw. Geometry matches the public MPC compositor
(``js/features/mpc-stripes.js``) and the corner rules in
``js/modules/card-preview.js``.

Those scripts draw on a MakePlayingCards full-bleed image, 69.09×93.98 mm.
A stripe starts at the outer edge, crosses the bleed (about 3.05×2.99 mm),
and continues ``stripeVisibleMm`` (4 mm) onto the 63×88 mm face. This
module builds that canvas, paints, then returns the cut face. ``create_pdf.py``
scales its whole input into the cut slot, so handing it the bleed canvas
would shrink the art by the bleed. The 4 mm that sits on the face is what
the PDF keeps, flush with the cut edge, and the sheet's own bleed continues
that edge color.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from card_upscaler.upscale import DEFAULT_DPI, IMAGE_SUFFIXES, save_png

# MakePlayingCards full bleed, from mpc-stripes.js. Cut size is the printed
# card; the difference is the bleed on both sides.
CARD_FULL_WIDTH_MM = 69.09
CARD_FULL_HEIGHT_MM = 93.98
CARD_CUT_WIDTH_MM = 63.0
CARD_CUT_HEIGHT_MM = 88.0
BLEED_X_MM = (CARD_FULL_WIDTH_MM - CARD_CUT_WIDTH_MM) / 2
BLEED_Y_MM = (CARD_FULL_HEIGHT_MM - CARD_CUT_HEIGHT_MM) / 2
FULL_BLEED_ASPECT = CARD_FULL_HEIGHT_MM / CARD_FULL_WIDTH_MM
ASPECT_TOLERANCE = 0.02
SLOTS_PER_SIDE = 24

# Calibration defaults from the same file, millimetres from the cut line.
FIRST_SLOT_OFFSET_MM = 7.25
SLOT_PITCH_MM = 3.1
STRIPE_THICKNESS_MM = 1.3
STRIPE_VISIBLE_MM = 4.0
DOT_DIAMETER_MM = 1.6
DOT_INSET_MM = 7.2
DOT_SPACING_MM = 2.6
HOLE_CLEARANCE_MM = 0.5

# Jig holes, fractions of the cut card (card-preview.js MARK_HOLES).
HOLE_DIAMETER = 0.03
HOLE_PROXY = (0.15, 0.05)  # inset from Side B, along from the slot-1 end
HOLE_POOL = (0.15, 0.95)
PROXY_MARK_COLOR = (0x3C, 0x58, 0x90)
POOL_MARK_COLOR = (0xEE, 0xEE, 0xEE)

_PRINTING_FOIL = re.compile(r"\s+\*[A-Za-z]+\*$")
_PRINTING_SET = re.compile(r"\s+\([A-Za-z0-9]{2,6}\)(\s+[A-Za-z0-9★†-]+)?$")
_INVALID_FILE_CHARS = re.compile(r"[<>:\"/\\|?*\x00-\x1f]")
_TRAILING_PAREN = re.compile(r"\s*\([^()]*\)\s*$")
_BRACKET_DECORATION = re.compile(r"\s*\[[^\]]*\]|\s*\{[^}]*\}")
_HEX_COLOR = re.compile(r"^#?([0-9A-Fa-f]{6}|[0-9A-Fa-f]{3}|[0-9A-Fa-f]{8})$")


@dataclass(frozen=True)
class Stripe:
    position: int
    color: tuple[int, int, int]
    mark_type: str
    group_id: str | None
    side: str


@dataclass(frozen=True)
class PrismCard:
    name: str
    normalized_name: str
    stripes: tuple[Stripe, ...]


@dataclass(frozen=True)
class _NamePattern:
    card_index: int
    exact: str
    wrapped: re.Pattern[str]


@dataclass(frozen=True)
class Layout:
    """Pixel layout of one full-bleed canvas. Cut edges follow the site."""

    width: int
    height: int
    px_per_mm: float
    cut_left: float
    cut_top: float
    cut_right: float
    cut_bottom: float
    paste_left: int
    paste_top: int
    face_width: int
    face_height: int

    @property
    def cut_width(self) -> float:
        return self.cut_right - self.cut_left

    @property
    def cut_height(self) -> float:
        return self.cut_bottom - self.cut_top


@dataclass(frozen=True)
class PrismFile:
    """A PRISM JSON export reduced to the fields the compositor draws."""

    name: str
    corner: str
    cards: tuple[PrismCard, ...]
    paint_proxy: bool
    pool_names: frozenset[str]
    _patterns: tuple[_NamePattern, ...]

    def card_for_filename(self, filename: str) -> PrismCard | None:
        """Match a fetch.py or MPC filename to a card, including copies.

        ``fetch.py`` writes ``{index}{name}{copy}.png`` (``1Lightning Bolt1.png``
        and ``1Lightning Bolt2.png`` are two copies). The site's compositor
        also strips a trailing ``(driveId)``, ``[set]``, and ``{artist}``.
        The longest card name wins.
        """
        stem = Path(filename).name
        stem = re.sub(r"\.(png|jpe?g|webp|tiff?)$", "", stem, flags=re.IGNORECASE)
        cleaned = _clean_filename_stem(stem)
        texts: list[str] = []
        for text in (stem, cleaned):
            if text and text not in texts:
                texts.append(text)
        for pattern in self._patterns:
            for text in texts:
                if text.casefold() == pattern.exact or pattern.wrapped.fullmatch(text):
                    return self.cards[pattern.card_index]
        return None

    def paints(self, card: PrismCard) -> bool:
        if any(stripe.mark_type in {"stripe", "dot"} for stripe in card.stripes):
            return True
        if self.paint_proxy:
            return True
        return card.normalized_name in self.pool_names


def strip_printing_suffix(name: str) -> str:
    """Drop a trailing ``(SET) 123`` or ``*F*`` the way ``parser.js`` does."""
    return _PRINTING_SET.sub("", _PRINTING_FOIL.sub("", name)).strip()


def normalize_card_name(name: str) -> str:
    """Lowercase front face, with printing suffixes removed."""
    front = name.split(" // ")[0].strip()
    return strip_printing_suffix(front).lower()


def clean_file_name(name: str) -> str:
    """Remove characters ``fetch.py`` removes before writing a PNG name."""
    return _INVALID_FILE_CHARS.sub("", name)


def is_full_bleed(width: int, height: int) -> bool:
    """True when the image already has the MPC full-bleed aspect.

    A 2976×4160 cut is about 2.8% away from that aspect, outside the site's
    2% tolerance, so a cut render is extended and a bleed render is not.
    """
    if width <= 0 or height <= 0:
        return False
    return abs(height / width - FULL_BLEED_ASPECT) / FULL_BLEED_ASPECT <= ASPECT_TOLERANCE


def layout_for_face(face_width: int, face_height: int) -> Layout:
    """Canvas that holds ``face`` plus the MPC bleed at the site's scale.

    Width is ``face_width * 69.09 / 63``, which is 3264 for a 2976 px face.
    Height adds the vertical bleed around the face actually pasted. For a
    2976×4160 upscale that is 3264×4442. A true 88 mm face at this scale is
    4157 px tall and the canvas would be 3264×4439; the upscaler's 4160 px
    face is what adds the extra rows.
    """
    width = round(face_width * CARD_FULL_WIDTH_MM / CARD_CUT_WIDTH_MM)
    px_per_mm = width / CARD_FULL_WIDTH_MM
    paste_left = round(BLEED_X_MM * px_per_mm)
    paste_top = round(BLEED_Y_MM * px_per_mm)
    paste_bottom = round(BLEED_Y_MM * px_per_mm)
    paste_right = width - paste_left - face_width
    if paste_right < 0:
        paste_right = round(BLEED_X_MM * px_per_mm)
        width = paste_left + face_width + paste_right
        px_per_mm = width / CARD_FULL_WIDTH_MM
    height = paste_top + face_height + paste_bottom
    return Layout(
        width=width,
        height=height,
        px_per_mm=px_per_mm,
        cut_left=BLEED_X_MM * px_per_mm,
        cut_top=BLEED_Y_MM * px_per_mm,
        cut_right=width - BLEED_X_MM * px_per_mm,
        cut_bottom=height - BLEED_Y_MM * px_per_mm,
        paste_left=paste_left,
        paste_top=paste_top,
        face_width=face_width,
        face_height=face_height,
    )


def layout_for_full_bleed(width: int, height: int) -> Layout:
    """``computeLayout`` for an image that is already full bleed."""
    px_per_mm = width / CARD_FULL_WIDTH_MM
    cut_left = BLEED_X_MM * px_per_mm
    cut_top = BLEED_Y_MM * px_per_mm
    cut_right = width - cut_left
    cut_bottom = height - cut_top
    paste_left = round(cut_left)
    paste_top = round(cut_top)
    return Layout(
        width=width,
        height=height,
        px_per_mm=px_per_mm,
        cut_left=cut_left,
        cut_top=cut_top,
        cut_right=cut_right,
        cut_bottom=cut_bottom,
        paste_left=paste_left,
        paste_top=paste_top,
        face_width=width - paste_left - round(width - cut_right),
        face_height=height - paste_top - round(height - cut_bottom),
    )


def load_prism(path: Path) -> PrismFile:
    """Read a PRISM JSON export. Raises ``ValueError`` when it is not one."""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("prism"), dict):
        raise ValueError("Not a PRISM JSON export (missing prism)")
    prism = data["prism"]
    cards_raw = prism.get("cards")
    if not isinstance(cards_raw, list):
        raise ValueError("Not a PRISM JSON export (missing prism.cards)")

    preferences = prism.get("preferences") if isinstance(prism.get("preferences"), dict) else {}
    corner = preferences.get("stripeStartCorner") or "top-right"
    if not isinstance(corner, str):
        corner = "top-right"

    cards: list[PrismCard] = []
    seen: set[str] = set()
    for raw in cards_raw:
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
            continue
        name = raw["name"].strip()
        normalized = normalize_card_name(name)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        stripes_raw = raw.get("stripes") if isinstance(raw.get("stripes"), list) else []
        cards.append(
            PrismCard(
                name=name,
                normalized_name=normalized,
                stripes=tuple(stripe for stripe in (_parse_stripe(item) for item in stripes_raw) if stripe),
            )
        )

    paint_proxy = bool(prism.get("useProxies") and prism.get("useProxyMarks"))
    return PrismFile(
        name=str(prism.get("name") or ""),
        corner=corner,
        cards=tuple(cards),
        paint_proxy=paint_proxy,
        pool_names=frozenset(_pool_names(prism)),
        _patterns=_name_patterns(cards),
    )


def render_full_bleed(image: Image.Image, card: PrismCard, prism: PrismFile) -> Image.Image:
    """Return a full-bleed canvas with this card's marks painted on it."""
    source = _paintable(image)
    if is_full_bleed(source.width, source.height):
        canvas = source.copy()
        layout = layout_for_full_bleed(canvas.width, canvas.height)
    else:
        layout = layout_for_face(source.width, source.height)
        canvas = _edge_extend(source, layout)
    _draw_marks(canvas, card, prism, layout)
    return canvas


def render_for_print(image: Image.Image, card: PrismCard, prism: PrismFile) -> Image.Image:
    """Paint marks and return the image ``create_pdf.py`` should consume.

    A cut-size source comes back at that same size: the bleed canvas is
    cropped to the face after painting, so the PDF does not scale the bleed
    into the art. A source that is already full bleed is returned full bleed.
    """
    full = render_full_bleed(image, card, prism)
    if is_full_bleed(image.width, image.height):
        return full
    layout = layout_for_face(image.width, image.height)
    return full.crop(
        (
            layout.paste_left,
            layout.paste_top,
            layout.paste_left + image.width,
            layout.paste_top + image.height,
        )
    )


def paint_directory(source: Path, destination: Path, prism: PrismFile) -> int:
    """Paint ``source`` into ``destination``. ``source`` is not modified.

    Cards the export names are written with marks. Every other image is
    copied unchanged, so the PDF still contains the whole deck. Returns how
    many images were painted.
    """
    source = Path(source)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for path in destination.iterdir():
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_SUFFIXES:
            path.unlink()
    if not source.is_dir():
        return 0
    marked = 0
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        target = destination / path.name
        card = prism.card_for_filename(path.name)
        if card is None or not prism.paints(card):
            shutil.copy2(path, target)
            continue
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
            dpi = _dpi(opened)
        save_png(render_for_print(image, card, prism), target, dpi)
        marked += 1
    return marked


def mark_directory(folder: Path, prism: PrismFile) -> int:
    """Paint ``prism`` onto matching images in ``folder``. Returns how many.

    Files whose names the export does not mention are not opened for writing.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    marked = 0
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        card = prism.card_for_filename(path.name)
        if card is None or not prism.paints(card):
            continue
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
            dpi = _dpi(opened)
        rendered = render_for_print(image, card, prism)
        temporary = path.with_name(f".{path.name}.prism-tmp")
        try:
            save_png(rendered, temporary, dpi)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        marked += 1
    return marked


def corner_config(corner: str) -> tuple[bool, bool]:
    """``(side_a_on_right, top_down)`` from a ``stripeStartCorner`` value."""
    text = corner or "top-right"
    return ("right" in text, "top" in text)


def _parse_stripe(raw: object) -> Stripe | None:
    if not isinstance(raw, dict):
        return None
    mark_type = raw.get("markType") or "stripe"
    if not isinstance(mark_type, str):
        mark_type = "stripe"
    position = raw.get("position")
    if isinstance(position, bool) or not isinstance(position, (int, float)):
        return None
    position = int(position)
    if position < 1 or position > SLOTS_PER_SIDE * 2:
        return None
    group = raw.get("groupId")
    group_id = group if isinstance(group, str) and group else None
    side = raw.get("side") if isinstance(raw.get("side"), str) else ""
    if mark_type == "membership":
        return Stripe(position, (0, 0, 0), "membership", group_id, side)
    if mark_type not in {"stripe", "dot", "proxy", "pool"}:
        mark_type = "stripe"
    color = _parse_color(raw.get("color"))
    return Stripe(position, color, mark_type, group_id, side)


def _parse_color(value: object) -> tuple[int, int, int]:
    if not isinstance(value, str) or not _HEX_COLOR.fullmatch(value.strip()):
        raise ValueError(f"PRISM stripe color must be hex, got {value!r}")
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(channel * 2 for channel in text)
    if len(text) == 8:
        text = text[:6]
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))


def _pool_names(prism: dict) -> set[str]:
    """Card names that get the white pool hole.

    The MPC page draws that hole only for a card with one quantity tier whose
    batch spans more than one logical deck (a split group counts as one).
    Two tiers print as separate images there; one deck image has no hole.
    """
    if not prism.get("usePoolMarks"):
        return set()
    decks = prism.get("decks") if isinstance(prism.get("decks"), list) else []
    groups = {
        group["id"]
        for group in (prism.get("splitGroups") or [])
        if isinstance(group, dict) and isinstance(group.get("id"), str)
    }
    buckets: dict[str, list[tuple[str, int]]] = {}
    for deck in decks:
        if not isinstance(deck, dict):
            continue
        group_id = deck.get("splitGroupId")
        logical = f"group:{group_id}" if isinstance(group_id, str) and group_id in groups else f"deck:{deck.get('id')}"
        for card in deck.get("cards") or []:
            if not isinstance(card, dict) or not isinstance(card.get("name"), str):
                continue
            key = normalize_card_name(card["name"])
            if not key:
                continue
            quantity = card.get("quantity") or 1
            if isinstance(quantity, bool) or not isinstance(quantity, (int, float)) or quantity < 1:
                quantity = 1
            buckets.setdefault(key, []).append((logical, int(quantity)))

    pooled: set[str] = set()
    for key, parts in buckets.items():
        tiers = sorted({quantity for _, quantity in parts})
        batches = [{logical for logical, quantity in parts if quantity >= tier} for tier in tiers]
        if len(batches) == 1 and len(batches[0]) > 1:
            pooled.add(key)
    return pooled


def _name_patterns(cards: list[PrismCard]) -> tuple[_NamePattern, ...]:
    ranked: list[tuple[int, int, str]] = []
    for index, card in enumerate(cards):
        front = card.name.split(" // ")[0]
        variants: list[str] = []
        seen: set[str] = set()
        for raw in (card.name, front, strip_printing_suffix(card.name), strip_printing_suffix(front)):
            cleaned = clean_file_name(raw).strip()
            folded = cleaned.casefold()
            if cleaned and folded not in seen:
                seen.add(folded)
                variants.append(cleaned)
        for variant in variants:
            ranked.append((len(variant), index, variant))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return tuple(
        _NamePattern(
            index,
            variant.casefold(),
            re.compile(rf"\d+{re.escape(variant)}\d+\Z", re.IGNORECASE),
        )
        for _, index, variant in ranked
    )


def _clean_filename_stem(stem: str) -> str:
    text = _BRACKET_DECORATION.sub(" ", stem)
    while True:
        peeled = _TRAILING_PAREN.sub("", text)
        if peeled == text:
            break
        text = peeled
    return re.sub(r"\s+", " ", text).strip()


def _paintable(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image.copy()
    if image.mode == "RGBA":
        return image.copy()
    return image.convert("RGB")


def _edge_extend(image: Image.Image, layout: Layout) -> Image.Image:
    """Replicate the face's edge pixels into the bleed."""
    face_w, face_h = image.size
    left = layout.paste_left
    top = layout.paste_top
    right = layout.width - left - face_w
    bottom = layout.height - top - face_h
    canvas = Image.new(image.mode, (layout.width, layout.height))
    canvas.paste(image, (left, top))
    if left:
        column = image.crop((0, 0, 1, face_h)).resize((left, face_h), Image.Resampling.NEAREST)
        canvas.paste(column, (0, top))
    if right:
        column = image.crop((face_w - 1, 0, face_w, face_h)).resize((right, face_h), Image.Resampling.NEAREST)
        canvas.paste(column, (left + face_w, top))
    if top:
        row = image.crop((0, 0, face_w, 1)).resize((face_w, top), Image.Resampling.NEAREST)
        canvas.paste(row, (left, 0))
    if bottom:
        row = image.crop((0, face_h - 1, face_w, face_h)).resize((face_w, bottom), Image.Resampling.NEAREST)
        canvas.paste(row, (left, top + face_h))
    _fill_corner(canvas, image.getpixel((0, 0)), 0, 0, left, top)
    _fill_corner(canvas, image.getpixel((face_w - 1, 0)), left + face_w, 0, right, top)
    _fill_corner(canvas, image.getpixel((0, face_h - 1)), 0, top + face_h, left, bottom)
    _fill_corner(canvas, image.getpixel((face_w - 1, face_h - 1)), left + face_w, top + face_h, right, bottom)
    return canvas


def _fill_corner(canvas: Image.Image, color: tuple[int, ...], x: int, y: int, width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        return
    canvas.paste(Image.new(canvas.mode, (width, height), color), (x, y))


def _draw_marks(canvas: Image.Image, card: PrismCard, prism: PrismFile, layout: Layout) -> None:
    side_a_right, top_down = corner_config(prism.corner)
    draw = ImageDraw.Draw(canvas)
    dot_counts: dict[str, int] = {}
    for stripe in card.stripes:
        if stripe.mark_type == "dot":
            dot_counts.setdefault(_group_key(stripe), 0)

    for stripe in card.stripes:
        if stripe.mark_type in {"membership", "proxy", "pool"}:
            continue
        on_right = _on_right(stripe.position, side_a_right)
        if stripe.mark_type == "dot":
            key = _group_key(stripe)
            local_index = dot_counts.get(key, 0)
            dot_counts[key] = local_index + 1
            cx, cy, radius = _dot_circle(layout, stripe.position, on_right, top_down, local_index)
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=stripe.color)
            continue
        x, y, width, height = _stripe_box(layout, stripe.position, on_right, top_down)
        draw.rectangle((x, y, x + width, y + height), fill=stripe.color)

    holes: list[tuple[str, tuple[int, int, int]]] = []
    if prism.paint_proxy:
        holes.append(("proxy", PROXY_MARK_COLOR))
    if card.normalized_name in prism.pool_names:
        holes.append(("pool", POOL_MARK_COLOR))
    for hole, color in holes:
        cx, cy, radius = _hole_circle(layout, hole, side_a_right, top_down)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=color)


def _group_key(stripe: Stripe) -> str:
    return stripe.group_id if stripe.group_id is not None else ""


def _on_right(position: int, side_a_right: bool) -> bool:
    """Slots 1–24 sit on Side A's edge. Slots 25–48 sit on the other edge.

    The ``side`` field does not pick the edge. A dot whose ``side`` is ``b``
    and whose ``position`` is the group's Side A slot is drawn on Side A.
    """
    on_primary = position <= SLOTS_PER_SIDE
    return side_a_right if on_primary else not side_a_right


def _slot_top(layout: Layout, position: int, top_down: bool) -> float:
    index = position - 1 if position <= SLOTS_PER_SIDE else position - SLOTS_PER_SIDE - 1
    offset = FIRST_SLOT_OFFSET_MM + index * SLOT_PITCH_MM
    thickness = STRIPE_THICKNESS_MM * layout.px_per_mm
    if top_down:
        return layout.cut_top + offset * layout.px_per_mm
    return layout.cut_bottom - offset * layout.px_per_mm - thickness


def _stripe_box(layout: Layout, position: int, on_right: bool, top_down: bool) -> tuple[float, float, float, float]:
    length = (BLEED_X_MM + STRIPE_VISIBLE_MM) * layout.px_per_mm
    thickness = STRIPE_THICKNESS_MM * layout.px_per_mm
    y = _slot_top(layout, position, top_down)
    x = layout.width - length if on_right else 0.0
    return x, y, length, thickness


def _dot_circle(
    layout: Layout, position: int, on_right: bool, top_down: bool, local_index: int
) -> tuple[float, float, float]:
    thickness = STRIPE_THICKNESS_MM * layout.px_per_mm
    y = _slot_top(layout, position, top_down) + thickness / 2
    inset = (DOT_INSET_MM + local_index * DOT_SPACING_MM) * layout.px_per_mm
    x = layout.cut_right - inset if on_right else layout.cut_left + inset
    return x, y, (DOT_DIAMETER_MM * layout.px_per_mm) / 2


def _hole_circle(layout: Layout, hole: str, side_a_right: bool, top_down: bool) -> tuple[float, float, float]:
    inset_frac, along_frac = HOLE_PROXY if hole == "proxy" else HOLE_POOL
    cut_width = layout.cut_width
    cut_height = layout.cut_height
    radius = (HOLE_DIAMETER * cut_width) / 2
    point_x = (inset_frac if side_a_right else 1 - inset_frac) * cut_width
    point_y = (along_frac if top_down else 1 - along_frac) * cut_height
    min_inset = (STRIPE_VISIBLE_MM + HOLE_CLEARANCE_MM) * layout.px_per_mm + radius
    from_side_b = point_x if side_a_right else cut_width - point_x
    inset = max(from_side_b, min_inset)
    x = layout.cut_left + inset if side_a_right else layout.cut_right - inset
    y = layout.cut_top + point_y
    return x, y, radius


def _dpi(image: Image.Image) -> int:
    dpi = image.info.get("dpi")
    if isinstance(dpi, tuple) and dpi and isinstance(dpi[0], (int, float)) and dpi[0] > 0:
        return int(round(dpi[0]))
    return DEFAULT_DPI
