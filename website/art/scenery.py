"""Draw the valley's scrolling layers and the small moving props.

    python website/art/scenery.py [WORK_DIR]

Each layer is one art pixel per image pixel and tiles sideways. With WORK_DIR, the generated prop
sprites are first copied into art/props in the shared palette; without it, the saved copies are used.
"""

import json
import math
import random
import sys
from pathlib import Path

from finish_sprites import to_palette
from PIL import Image, ImageColor, ImageDraw

HERE = Path(__file__).parent
ASSETS = HERE.parent / "src/assets"
PALETTE = json.loads((HERE / "palette.json").read_text())
WIDTH = 640
MIDDLE = WIDTH // 2
PROPS = ("tree-round", "tree-pine", "bush", "rock", "cabin", "sign")
GROUND_TOP = 8


def rgba(color: str) -> tuple[int, ...]:
    return ImageColor.getcolor(PALETTE.get(color, color), "RGBA")


def ridge(base: float, waves: list[tuple[int, float, float]]) -> list[int]:
    """Heights that repeat exactly every WIDTH pixels. A wave is (cycles, size, phase)."""
    return [
        round(
            base + sum(a * math.sin(2 * math.pi * n * x / WIDTH + phase) for n, a, phase in waves)
        )
        for x in range(WIDTH)
    ]


def fill(image: Image.Image, tops: list[int], bands: list[tuple[int, str]]) -> None:
    """Fill below a ridge. Bands are (depth, color), with a checkered row where they meet."""
    for x, top in enumerate(tops):
        for y in range(max(top, 0), image.height):
            depth = y - top
            index = max(i for i, (start, _) in enumerate(bands) if depth >= start)
            following = bands[index + 1][0] if index + 1 < len(bands) else None
            if following is not None and following - depth <= 2 and (x + y) % 2:
                index += 1
            image.putpixel((x, y), rgba(bands[index][1]))


def mountains() -> Image.Image:
    image = Image.new("RGBA", (WIDTH, 110))
    far = ridge(34, [(3, 14, 0.4), (7, 7, 1.9), (17, 3, 0.2), (41, 1.2, 2.0)])
    near = ridge(56, [(4, 10, 2.6), (9, 6, 0.3), (23, 2, 1.1)])
    fill(image, far, [(0, "#c3e0dc"), (7, "#a9d2d2"), (30, "#b9dbd6")])
    fill(image, near, [(0, "#a3cfc4"), (5, "#8ec1b8"), (28, "#a0ccba")])
    return image


def hills() -> Image.Image:
    image = Image.new("RGBA", (WIDTH, 90))
    tops = ridge(26, [(2, 9, 1.0), (5, 5, 2.2), (11, 1.5, 0)])
    rng = random.Random(7)
    for _ in range(46):
        x, size = rng.randrange(WIDTH), rng.randint(8, 15)
        foot = tops[x] + 3
        for row in range(size):
            half = (row % 4 + row // 3) // 2 + (row > 2)
            for dx in range(-half, half + 1):
                color = "#74ab85" if dx < 0 else "#619a7b"
                image.putpixel(((x + dx) % WIDTH, foot - size + row), rgba(color))
    fill(image, tops, [(0, "#a5cf8a"), (4, "#8fc081"), (26, "#82b57c")])
    return image


def meadow(props: dict[str, Image.Image]) -> Image.Image:
    image = Image.new("RGBA", (WIDTH, 130))
    tops = ridge(84, [(1, 5, 1.6), (3, 4, 0.5), (8, 1, 0)])
    fill(image, tops, [(0, "moss-light"), (3, "#7fb257"), (18, "#6fa556")])
    # Offsets from the middle of the screen, back to front. The middle stays clear for the words.
    placed = (
        ("tree-pine", -236, 1), ("tree-pine", -208, 4), ("tree-round", -172, 3),
        ("bush", -136, 6), ("tree-pine", 116, 1), ("cabin", 160, 4), ("bush", 204, 7), ("sign", 82, 6),
        ("tree-round", 238, 3), ("tree-pine", 276, 5), ("rock", -276, 7), ("tree-pine", -302, 2),
    )  # fmt: skip
    for name, offset, sink in placed:
        prop = props[name]
        x = MIDDLE + offset - prop.width // 2
        foot = tops[(MIDDLE + offset) % WIDTH] + sink
        image.alpha_composite(prop, (max(0, min(x, WIDTH - prop.width)), foot - prop.height))
    speckle(image, tops, 20, 150, ("moss-light", "#5d9a5a"), seed=3)
    return image


def speckle(
    image: Image.Image, tops: list[int], depth: int, count: int, colors: tuple[str, ...], seed: int
) -> None:
    rng = random.Random(seed)
    for _ in range(count):
        x = rng.randrange(WIDTH - 2)
        y = tops[x] + 5 + rng.randrange(depth)
        if y < image.height:
            image.putpixel((x, y), rgba(rng.choice(colors)))
            image.putpixel((x + 1, y), rgba(rng.choice(colors)))


def crack_edges(height: int) -> list[tuple[int, int]]:
    """Left and right edge of the crack on each row, as offsets from the middle."""
    rng = random.Random(12)
    left, right, edges = 12.0, 36.0, []
    for y in range(height):
        if y % 5 == 0:
            step = (rng.choice((-1.6, 0.9, -0.9)), rng.choice((1.6, -0.9, 0.9)))
        left += step[0]
        right += step[1]
        edges.append((round(left), round(right)))
    return edges


def ground() -> Image.Image:
    image = Image.new("RGBA", (WIDTH, 64))
    tops = [GROUND_TOP] * WIDTH
    fill(
        image,
        tops,
        [(0, "moss-light"), (2, "moss"), (7, "moss-dark"), (9, "bark"), (34, "bark-dark")],
    )
    rng = random.Random(5)
    for x in range(WIDTH):
        # Grass hangs over the soil in uneven tufts.
        for y in range(rng.choice((0, 1, 2, 2, 3, 4))):
            image.putpixel((x, GROUND_TOP + 9 + y), rgba("moss-dark"))
        if rng.random() < 0.16:
            for y in range(rng.randint(1, 3)):
                image.putpixel((x, GROUND_TOP - 1 - y), rgba("moss" if y else "moss-light"))
    draw = ImageDraw.Draw(image)
    for _ in range(70):
        x, y, size = rng.randrange(4, WIDTH - 12), rng.randrange(25, 60), rng.randint(2, 6)
        draw.rounded_rectangle(
            (x, y, x + size, y + size // 2), 1, rgba("tan" if y < 38 else "bark")
        )
    for _ in range(26):
        x = rng.randrange(6, WIDTH - 6)
        petal = rgba(rng.choice(("paper", "coral-light", "gold")))
        for dx, dy in ((-1, -3), (1, -3), (0, -4), (0, -2)):
            image.putpixel((x + dx, GROUND_TOP + dy), petal)
        image.putpixel((x, GROUND_TOP - 3), rgba("coral"))
        image.putpixel((x, GROUND_TOP - 1), rgba("moss-dark"))
    for y, (left, right) in enumerate(crack_edges(image.height - GROUND_TOP)):
        row = y + GROUND_TOP
        for x in range(MIDDLE + left, MIDDLE + right + 1):
            image.putpixel((x, row), rgba("plum"))
        # Light catches the right-hand wall.
        image.putpixel((MIDDLE + left, row), rgba("bark-dark"))
        for dx in range(2):
            image.putpixel(
                (MIDDLE + right - dx, row), rgba("coral-light" if y > 7 else "moss-light")
            )
    for y in range(GROUND_TOP):
        for x in range(MIDDLE + 11, MIDDLE + 38):
            image.putpixel((x, y), (0, 0, 0, 0))
    return image


def clouds() -> Image.Image:
    image = Image.new("RGBA", (WIDTH, 80))
    draw = ImageDraw.Draw(image)
    shapes = ((60, 34, 1.0), (215, 58, 0.6), (350, 26, 0.8), (520, 48, 1.1))
    puffs = ((-22, 0, 9), (-9, -7, 12), (8, -4, 11), (22, 1, 8))
    for color, dy in (("#c4e6e6", 2), ("#dff3ef", 0)):
        for x, y, size in shapes:
            for px, py, radius in puffs:
                r = radius * size
                cx, cy = x + px * size, y + py * size + dy
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), rgba(color))
    for x, y, size in shapes:
        draw.rectangle((0 + x - 40, y + round(5 * size), x + 40, y + 24), (0, 0, 0, 0))
    return image


def sun() -> Image.Image:
    image = Image.new("RGBA", (44, 44))
    draw = ImageDraw.Draw(image)
    draw.ellipse((0, 0, 43, 43), rgba("#fdf0c8"))
    draw.ellipse((6, 6, 37, 37), rgba("gold"))
    return image


def cube() -> Image.Image:
    image = Image.new("RGBA", (16, 16))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 15, 15), rgba("moss-light"), rgba("plum"))
    draw.rectangle((1, 5, 14, 14), rgba("moss"))
    draw.line((1, 14, 14, 14), rgba("moss-dark"))
    draw.line((14, 5, 14, 14), rgba("moss-dark"))
    for corner in ((0, 0), (15, 0), (0, 15), (15, 15)):
        image.putpixel(corner, (0, 0, 0, 0))
    return image


def capsule() -> Image.Image:
    """A sealed failure: the cube inside glass, with a coral cap."""
    image = Image.new("RGBA", (28, 40))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 27, 39), 12, rgba("glass-light"), rgba("plum"), 2)
    draw.rounded_rectangle((2, 2, 25, 24), 10, rgba("coral"))
    draw.rectangle((2, 13, 25, 26), rgba("glass-light"))
    draw.rectangle((2, 12, 25, 13), rgba("plum"))
    draw.line((22, 6, 22, 11), rgba("coral-dark"), 2)
    draw.line((6, 6, 6, 9), rgba("coral-light"), 2)
    draw.line((23, 14, 23, 30), rgba("glass"), 3)
    image.alpha_composite(cube(), (6, 18))
    draw.line((4, 16, 4, 28), rgba("glass-white"), 1)
    return image


def main() -> None:
    folder = HERE / "props"
    folder.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        colors = [ImageColor.getrgb(value) for value in PALETTE.values()]
        for name in PROPS:
            source = Image.open(Path(sys.argv[1]) / "sprites" / f"{name}-body.png")
            to_palette(source.convert("RGBA"), colors).save(folder / f"{name}.png", optimize=True)
    props = {name: Image.open(folder / f"{name}.png").convert("RGBA") for name in PROPS}
    props = {name: prop.crop(prop.getbbox()) for name, prop in props.items()}
    layers = {
        "sun": sun(),
        "clouds": clouds(),
        "mountains": mountains(),
        "hills": hills(),
        "meadow": meadow(props),
        "ground": ground(),
        "cube": cube(),
        "capsule": capsule(),
    }
    for name, layer in layers.items():
        layer.save(ASSETS / f"{name}.png", optimize=True)


if __name__ == "__main__":
    main()
