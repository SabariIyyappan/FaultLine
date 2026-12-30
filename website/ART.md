# Art credits and how to remake it

All artwork is original to FaultLine. It is made in three steps: an image model draws a concept, a
second model turns it into true pixels, and scripts and hand edits finish it.

| Step | Tool | Version | Licence |
| --- | --- | --- | --- |
| Concepts | [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), run with [mflux](https://github.com/mflux-community/mflux) 0.25.0 | `mflux-community/flux2-klein-4b-mflux-q4` at `794cd159` | Apache-2.0 (model) |
| Pixel sprites | [xpixel-flux2](https://github.com/rhinoc/xpixel-flux2) by rhinoc | code `2f388de1`, weights `aa051a63`, FLUX.2 VAE `e7b7dc27` | Code Apache-2.0, weights CC BY-SA 4.0 |
| Faulty: sprites, logo, favicons | redrawn in code from the b-pill concept, `art/faulty.py` | this repository | Apache-2.0 |
| Trees, bush, rock, cabin, sign | FLUX.2 klein and xpixel, as above; prompts in `art/props.json` | saved in `art/props/` | as above |
| Sky, hills, ground, crack, cube, capsule | drawn in code, `art/scenery.py` | this repository | Apache-2.0 |
| Concept palette and crack-smile | `art/finish_sprites.py` | this repository | Apache-2.0 |
| Robot clip, posters and README GIF | filmed in the LIBERO simulator by `scripts/film_libero.py`, cut by `scripts/edit_clip.py` | this repository | Apache-2.0; scene assets from LIBERO |
| Social image | composed by `art/social.py` from the art above | this repository | Apache-2.0 |
| 16 px icons | drawn by hand in `art/icons.json` | this repository | Apache-2.0 |

The xpixel licence note says that images made with its weights are free to use. The weights
themselves are not included here.

Fonts: [Pixelify Sans](https://fontsource.org/fonts/pixelify-sans) (wordmark only), [IBM Plex Sans](https://fontsource.org/fonts/ibm-plex-sans) and
[IBM Plex Mono](https://fontsource.org/fonts/ibm-plex-mono), all under the SIL Open Font License
1.1.

## Remake the site's artwork

These need only Python with Pillow, and no image model:

```bash
python website/art/faulty.py      # sprite sheet, logo, favicons
python website/art/scenery.py     # scenery layers, cube, capsule
```

To make the props again from their prompts, with the art environment described below:

```bash
PY=.faultline/venvs/art/bin/python
$PY website/art/generate.py props.json .faultline/art/concepts
$PY website/art/make_sprites.py .faultline/art tree-round=41:60 tree-pine=52:64 bush=61:30 \
  rock=72:32 cabin=81:72 sign=91:28
$PY website/art/scenery.py .faultline/art
```

## Remake the mascot concepts

This needs an Apple silicon Mac. The prompts and seeds are in `art/concepts.json`. The tools live
in their own environment, and output goes to the git-ignored `.faultline/art/`.

```bash
PY=.faultline/venvs/art/bin/python
$PY website/art/generate.py concepts.json .faultline/art/concepts
$PY website/art/make_sprites.py .faultline/art a-belly=12 b-pill=23 c-globe=34
$PY website/art/finish_sprites.py .faultline/art
$PY website/art/contact_sheet.py .faultline/art a-belly=12 b-pill=23 c-globe=34
```

**Safety note:** at the pinned commit, `src/xpixel/pixel_decoder.py` line 155 calls `torch.load`
with `weights_only=False`, which can run code from a downloaded file. The scripts here never call
it, and we install the package with that line changed to `weights_only=True`. Do the same.
