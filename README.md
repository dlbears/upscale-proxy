# card-upscaler

Turn a folder of card images, usually ~300 DPI fetches, into maximum-quality
1200 DPI PNGs for [silhouette-card-maker](https://github.com/Alan-Cha/silhouette-card-maker)
`create_pdf.py`. The upscaler is a separate package. It does not import that
project. Model choice follows [Cardwright](https://github.com/Boffo90/cardwright).

Python 3.11+.

## Install

```bash
git submodule update --init
python -m pip install -e .
python -m card_upscaler setup
```

Install `".[dev]"` instead when you want pytest. Install `".[deck]"` as well
for the one-command deck pipeline below. That extra is the subset of
silhouette-card-maker's dependencies that `fetch.py` and `create_pdf.py` import.

`setup` downloads the Real-ESRGAN ncnn Vulkan binary and the model files into
the user cache. The first `upscale` does the same download if `setup` has not
been run. Weights and binaries are not part of this repository.

| OS | Cache |
| --- | --- |
| Linux | `~/.cache/card_upscaler` |
| macOS | `~/Library/Caches/card_upscaler` |
| Windows | `%LOCALAPPDATA%\card_upscaler\Cache` |

Both `python -m card_upscaler` and the `card-upscaler` console script call the
same CLI.

## One command

Check out the submodule, install the deck extra, then fetch, upscale, and
write the PDF in one step. `--deck` is a local text file or an https URL.

```bash
git submodule update --init
python -m pip install -e ".[deck]"
python -m card_upscaler deck --deck deck.txt --output proxies.pdf
python -m card_upscaler deck --deck https://www.moxfield.com/decks/example --output proxies.pdf
python -m card_upscaler deck --deck deck.txt --output proxies.pdf --prism prism.json --work ./deck-work
```

`--prism` is a [PRISM](https://prismmtg.com) JSON export (`{"prism": {"cards": [...]}}`).
Each name in `prism.cards` is painted with that entry's `stripes`, including
every copy `fetch.py` wrote (`1Lightning Bolt1.png` and `1Lightning Bolt2.png`
are both Lightning Bolt). `position` 1–24 is the corner's Side A edge and
25–48 is the other edge. `color` is hex. `markType` `stripe` is a bar and
`dot` is a circle inset from that same edge; `membership` is not drawn. The
corner is `preferences.stripeStartCorner` (default `top-right`). A navy proxy
hole is added when the file sets both `useProxies` and `useProxyMarks`. A
white pool hole is added when `usePoolMarks` is on and the card sits in
exactly one quantity tier across more than one deck (a split group counts as
one deck).

Pass `--work` so the unmarked upscales survive the run. They are the source
cache, and the painted images are a separate directory the PDF is built from:

| Path | What it holds |
| --- | --- |
| `deck-work/source/front` | Unmarked upscaled fronts. Not rewritten when marks change. |
| `deck-work/source/double_sided` | Unmarked upscaled double-sided faces. |
| `deck-work/source/deck.json` | Which deck those upscales belong to. |
| `deck-work/marked/front` | Fronts with PRISM marks. This is what the PDF reads. |
| `deck-work/marked/double_sided` | Double-sided faces with marks. |

Cards the file does not name are copied into `marked/` with no stripes. The
files in `source/` stay the plain upscale. Run the same command again after
editing the PRISM JSON and only the marks are painted again; fetch and
upscale are skipped. Editing the local deck list changes `deck.json`'s hash,
so that run fetches again. A URL is reused for as long as the URL is the
same. Omit `--work` and the split still happens, inside a temporary directory
that is removed after the PDF, so there is no cache to repaint from.

The site paints on a MakePlayingCards full-bleed image, 69.09×93.98 mm,
about 3264×4440 px at 1200 DPI. A stripe runs from that outer edge through
the 3.05 mm bleed and 4 mm onto the 63×88 mm face. This command builds that
canvas (3264×4442 for a 2976×4160 face; the extra rows are the upscaler's
4160 px height, where a true 88 mm face would be 4157 px and the canvas
3264×4439) and paints there. `create_pdf.py` scales its input to the cut
slot, so the file it reads is the cut face of that canvas, still 2976×4160.
The 4 mm of each stripe on the face stays flush with the edge, and the
sheet's own bleed continues that edge color. The bleed portion of the stripe
stays outside the cut.

`plugins/mtg/fetch.py` downloads Scryfall `version=png` (the largest image
that API publishes) into the submodule's `game/front` and `game/double_sided`.
Images already in those two folders, and upscales already in `--work`, stay
cached. The PDF is built from a staging copy of only the cards on the
supplied deck list, so a later run with a different list does not print the
earlier cards. A back image already in `game/back` is left in place and used.
When that folder has no back image and the deck has no double-sided cards,
the PDF is fronts only (`--only_fronts`). When the deck also has a
double-sided card, `create_pdf.py` cannot use `--only_fronts` and still
writes a back page after every front page. Back pages that contain a
double-sided face stay in the PDF. Back pages with no card art are left
out. The upscale step uses `--quality max`:
one tile covering the card, automatic model selection, no `--fast` and no
lighter model.
`--jobs` defaults to 6. That is the throughput peak measured on this Apple
M4 Max (12 performance cores, 4 efficiency cores, 40-core GPU, 128 GB
unified memory) with UltraSharp at quality max on 745×1040 PNGs. Jobs 8, 12,
and 16 still finish (each process is about 440 MB) and they get slower
because they share one GPU.

The PDF is `create_pdf.py` with:

```bash
--paper_size letter --card_size standard --registration 4 --ppi 1200
```

Those flags omit `--borderless`, so `create_pdf.py` uses the default
`letter` / `standard` layout: version 6 (`letter-standard-v6`,
4 columns by 2 rows). Passing `--borderless` would select version 2
(`letter-standard-borderless-v2`, 3 columns by 3 rows).
`--registration 4` draws four corner marks. The script's own default is 3,
and there is no `--template` flag. `--ppi` defaults to 300; the deck
command passes 1200. `--only_fronts` is added when there is no back image
and no double-sided card. A mixed deck keeps each back page that has a
double-sided face and omits back pages with no card art.

## Workflow

Check out the silhouette-card-maker submodule before the commands below. It is
a gitlink at `third_party/silhouette-card-maker` (pinned commit); its files
are not copied into this tree.

```bash
git submodule update --init
```

```bash
python fetch_cards.py --deck decklist.txt --output ./raw/
python -m card_upscaler upscale --input ./raw/ --output ./upscaled/ --dpi 1200
python create_pdf.py --input ./upscaled/ --output proxies.pdf --template letter-standard-v6
```

The submodule's scripts use their own flags. `plugins/mtg/fetch.py` reads a
decklist and writes into `game/front`. `create_pdf.py` reads a folder of front
images. Letter paper with the standard card uses layout version 6, which is
the `letter-standard-v6` template above:

```bash
python third_party/silhouette-card-maker/plugins/mtg/fetch.py decklist.txt mtga
python -m card_upscaler upscale --input ./raw/ --output ./upscaled/ --dpi 1200
python third_party/silhouette-card-maker/create_pdf.py \
  --front_dir_path ./upscaled/ \
  --output_path proxies.pdf \
  --paper_size letter \
  --card_size standard \
  --ppi 1200
```

Point `--input` at wherever the fetch step wrote the images (`game/front` if
you used `fetch.py` as-is).

## CLI

```bash
python -m card_upscaler upscale --input ./fetched_cards/ --output ./upscaled_cards/
python -m card_upscaler upscale --input ./fetched_cards/ --output ./upscaled_cards/ --dpi 1200 --quality max
python -m card_upscaler upscale --input ./fetched_cards/ --output ./upscaled_cards/ --model ultrasharp
python -m card_upscaler setup
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dpi` | `1200` | Value stored in the PNG `pHYs` chunk. The pixel canvas stays 2976×4160. |
| `--quality` | `max` | `max` processes the whole image as one tile. `fast` uses a 256 px tile. |
| `--fast` | off | Same as `--quality fast`, and it wins if both are passed. Does not switch models. |
| `--model` | auto | One model for every image this run. `ultrasharp` is the short name for UltraSharp. |
| `--passes` | `1` | `2` enables test-time augmentation (`-x`), a real refinement at the same 4× scale. `3` and above are rejected because another pass would upscale again. |
| `--jobs` | CPU count | Parallel processes. |
| `--sidecar` | none | JSON or CSV metadata. See below. |

Only the top level of `--input` is read. Hidden files are skipped. Output
files keep the original stem and are always PNG (`Card.jpg` becomes
`Card.png`). Two inputs that share a stem are an error.

## Output size

A standard Magic or Pokémon card is 63 mm × 88 mm. This tool treats that as
**2.48 in × 3.4667 in**, which at 1200 DPI is **2976 × 4160 px**. The width is
63 mm at 1200 DPI. The height is exactly four times a 1040 px Scryfall PNG
(88 mm at 1200 DPI would round to 4157 px; 4160 keeps the 4× grid).

Each image is upscaled 4×, then fitted to that canvas:

- If the aspect ratio is within 1.5% of 2976:4160, it is resized to exactly
  2976×4160.
- Otherwise it is scaled uniformly and letterboxed with black bars. Nothing
  is cropped.
- A landscape image whose aspect matches a standard card on its side (within
  10%) is rotated upright first.
- EXIF orientation is applied before either of those steps.

The AI model is skipped only when the source is already at least 2976×4160
**and** it is not a lossy format (JPEG, JFIF, WebP). A lossless image that
skips the model still gets DPI metadata. An exact-size PNG keeps its pixel
mode, including 16-bit, when Pillow can write that mode. The ncnn binary
itself always emits 8-bit RGB, so a modeled image is 8-bit.

## Models

Quality-first. Auto mode never substitutes a lighter model. `--fast` only
shrinks the tile.

| Id | CLI alias | Role | License |
| --- | --- | --- | --- |
| `realesr-animevideov3` | `animevideov3` | AnimeVideo v3 x4. Older paper scans. | BSD-3-Clause |
| `ultrasharp-4x` | `ultrasharp` | 4x-UltraSharp (Kim2091). Default for modern illustrated / digital cards. | Non-commercial |
| `high-fidelity-4x` | `high-fidelity` | Upscayl High Fidelity (4x-NMKD-Superscale family). Manual alternative. | Non-commercial |
| `realesrgan-x4plus` | `realesrgan` | Real-ESRGAN x4+. Photorealistic sets. | BSD-3-Clause |

Official weights (`realesrgan-x4plus`, `realesr-animevideov3`) come from the
[Real-ESRGAN v0.2.5.0 release](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0)
together with `realesrgan-ncnn-vulkan`. That release publishes one zip each
for Linux (`ubuntu`), macOS, and Windows. macOS arm64 and macOS x64 both use
the macOS zip. UltraSharp and High Fidelity are downloaded from the files
Upscayl publishes at `upscayl/upscayl` `resources/models/`.

### Auto selection

Same order as Cardwright. A release date, when it is present, decides on its
own. File size is only the fallback for a file with no date.

1. Set code `msc`, `spm`, or `mar` (any case) → `realesrgan-x4plus`.
2. Release date on or after 2023-06-01 → `ultrasharp-4x`.
3. Release date before 2023-06-01 → `realesr-animevideov3`, even if the file is small.
4. No date, and file size under 1.35 MB (1,350,000 bytes) → `ultrasharp-4x`.
5. Otherwise (no date and size at least 1.35 MB, or no size either) → `realesr-animevideov3`.

`--model` overrides every image. A sidecar `model` overrides auto for that
file only.

```json
{
  "Bolt.png": {"set_code": "woe", "released_at": "2023-09-08"},
  "Spider-Man.png": {"set_code": "spm", "released_at": "2025-09-26"}
}
```

```csv
filename,set_code,released_at,model
Bolt.png,woe,2023-09-08,
Old Scan.png,mh2,2021-06-18,realesr-animevideov3
```

Keys are filenames. `set_code`, `released_at`, and `model` are the fields
that matter (`set`, `release_date`, and a list of rows are accepted too).

## Quality defaults

Aimed at an Apple M4 Max with 128 GB of unified memory. This package does
not reduce the tile, downsample the source before the model, or swap in a
lite model unless you pass `--fast` or `--quality fast`.

- **Tile.** `--quality max` sets `-t` to the longer side of the source,
  rounded up to a multiple of 32, so the card is one tile. The binary's
  default of `0` would cap the tile at 200 px. `--fast` passes `-t 256`.
- **Passes.** `--passes 2` adds `-x` (test-time augmentation): the binary
  averages flipped inferences. That is a real refinement and it does not
  change the 4× scale. There is no second upscale pass.
- **Parallelism.** One process per CPU, override with `--jobs`. Output names
  stay stable.
- **Bit depth.** Preserved when the only work is stamping DPI onto an
  already-sized lossless image. Modeled output is 8-bit because the ncnn
  encoder writes 8-bit PNG.

## Licenses

- The Real-ESRGAN engine and the official models (`realesrgan-x4plus`,
  `realesr-animevideov3`) are **BSD-3-Clause**.
- **UltraSharp (Kim2091)** and **High Fidelity**, as published by Upscayl,
  are **non-commercial**. They are for personal / non-commercial use only.

This package downloads those files on your machine. It does not relicense
them.

## Tests

```bash
python -m pytest
```

Selection, sidecars, DPI metadata, and the engine command are covered
without a GPU and without downloading weights. The subprocess is mocked.
`tests/test_silhouette_integration.py` runs only after
`git submodule update --init`. It checks that a skipped, already-sized PNG
keeps its filename, is a PNG, carries 1200 DPI, and is 2976×4160, which is
what `create_pdf.py` consumes for a standard card.
