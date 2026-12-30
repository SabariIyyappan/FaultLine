"""Build the mascot contact sheet: concept, 64 px sprite, and 16 px icons side by side.

    python website/art/contact_sheet.py WORK_DIR a-belly=11 b-pill=21 c-globe=31

WORK_DIR holds concepts/NAME_seed_SEED.png and sprites/NAME.png.
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

HERE = Path(__file__).parent
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
INK, PAPER = "#2b2438", "#fdf3df"
ROW, MARGIN, HEADER = 420, 30, 60


def icon(rows: list[str], palette: dict[str, str]) -> Image.Image:
    if len(rows) != 16 or any(len(row) != 16 for row in rows):
        raise ValueError("an icon must be 16 by 16")
    image = Image.new("RGBA", (16, 16))
    for y, row in enumerate(rows):
        for x, key in enumerate(row):
            if key != ".":
                image.putpixel((x, y), ImageColor.getcolor(palette[key], "RGBA"))
    return image


def mono(rows: list[str], color: str) -> Image.Image:
    return icon(["".join("K" if key == "K" else "." for key in row) for row in rows], {"K": color})


def scaled(image: Image.Image, factor: int) -> Image.Image:
    return image.resize((image.width * factor, image.height * factor), Image.Resampling.NEAREST)


def main() -> None:
    work = Path(sys.argv[1])
    spec = json.loads((HERE / "icons.json").read_text())
    picks = [pick.split("=") for pick in sys.argv[2:]]
    sheet = Image.new("RGB", (1500, HEADER + ROW * len(picks)), PAPER)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(FONT, 22)
    titles = (
        (30, "Concept"),
        (440, "64 px sprite"),
        (830, "16 px icon"),
        (1120, "Real size and one colour"),
    )
    for x, title in titles:
        draw.text((x, 18), title, INK, font)

    for index, (name, seed) in enumerate(picks):
        top = HEADER + index * ROW
        concept = Image.open(work / "concepts" / f"{name}_seed_{seed}.png").convert("RGB")
        sheet.paste(concept.resize((360, 360), Image.Resampling.LANCZOS), (MARGIN, top))
        sprite = Image.open(work / "sprites" / f"{name}.png").convert("RGBA")
        big = scaled(sprite, 5)
        sheet.paste(big, (440 + (340 - big.width) // 2, top + (360 - big.height) // 2), big)
        rows = spec["icons"][name]
        small = icon(rows, spec["palette"])
        big = scaled(small, 15)
        sheet.paste(big, (830, top + 60), big)
        # A browser tab on light and dark, at real size and doubled for dense screens.
        for x, background, line in ((1120, "#ffffff", INK), (1300, "#23202b", PAPER)):
            draw.rectangle((x, top + 60, x + 160, top + 300), background)
            line_icon = mono(rows, line)
            for image, dx, dy in (
                (small, 20, 24),
                (scaled(small, 2), 60, 16),
                (line_icon, 20, 84),
                (scaled(line_icon, 2), 60, 76),
                (scaled(line_icon, 6), 32, 130),
            ):
                sheet.paste(image, (x + dx, top + 60 + dy), image)
        draw.text((MARGIN, top + 370), name, INK, font)
    sheet.save(work / "mascot-contact-sheet.png")


if __name__ == "__main__":
    main()
