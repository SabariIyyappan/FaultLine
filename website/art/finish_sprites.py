"""Map sprite bodies to the shared palette and draw the crack that doubles as a smile.

    python website/art/finish_sprites.py WORK_DIR

The smile is drawn here because the image model draws either a crack or a smile, never both.
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw

HERE = Path(__file__).parent
# Offsets from the middle of the smile's top edge. Each list is one crack line.
SMILE = [
    [(-8, 0), (-4, 4), (0, 2), (4, 4), (8, 0)],
    [(4, 4), (6, 7)],
]
# A crack running up from the corner. The globe has an eye there, so it goes without.
BRANCH = [(8, 0), (7, -2), (10, -4)]
SMILES = {"a-belly": (24, 41), "b-pill": (24, 36), "c-globe": (26, 38)}


def to_palette(image: Image.Image, colors: list[tuple[int, ...]]) -> Image.Image:
    result = Image.new("RGBA", image.size)
    for x in range(image.width):
        for y in range(image.height):
            *rgb, alpha = image.getpixel((x, y))
            if alpha:
                nearest = min(
                    colors, key=lambda c: sum((a - b) ** 2 for a, b in zip(c, rgb, strict=True))
                )
                result.putpixel((x, y), (*nearest, 255))
    return result


def main() -> None:
    sprites = Path(sys.argv[1]) / "sprites"
    palette = json.loads((HERE / "palette.json").read_text())
    colors = [ImageColor.getrgb(value) for value in palette.values()]
    for name, (x, y) in SMILES.items():
        sprite = to_palette(Image.open(sprites / f"{name}-body.png").convert("RGBA"), colors)
        draw = ImageDraw.Draw(sprite)
        for line in [*SMILE, *([] if name == "c-globe" else [BRANCH])]:
            draw.line([(x + dx, y + dy) for dx, dy in line], palette["plum"], 1)
            draw.line([(x + dx, y + dy + 1) for dx, dy in line], palette["plum"], 1)
        sprite.save(sprites / f"{name}.png")


if __name__ == "__main__":
    main()
