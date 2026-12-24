"""Draw Faulty's sprite sheet, logo, and favicons.

    python website/art/faulty.py

Faulty is redrawn here from the b-pill concept as separate parts, so every pose stays on model.
Writes to website/src/assets, website/src/data, and website/public.
"""

import json
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw

HERE = Path(__file__).parent
SITE = HERE.parent
PALETTE = {
    name: ImageColor.getcolor(value, "RGBA")
    for name, value in json.loads((HERE / "palette.json").read_text()).items()
}
KEYS = {
    "#": "plum",
    "c": "cream",
    "l": "coral-light",
    "t": "tan",
    "p": "paper",
    "o": "coral",
    "d": "coral-dark",
    "w": "glass-white",
    "1": "glass-light",
    "2": "glass",
    "3": "glass-dark",
    "a": "moss-light",
    "b": "moss",
    "e": "moss-dark",
}
CELL = (64, 80)
# Where the 48 by 64 drawing sits inside a cell. The space above is for jumps and symbols.
ORIGIN = (8, 16)

ARM_DOWN = """
....##
...#c#
..#cc#
.#ccc#
.#ccl#
#cccl#
#ccl##
#ccl#.
#ccl#.
#ccl#.
#clt#.
.###..
"""
ARM_OUT = """
.####...
#ccccc##
#ccccccc
#lcccccc
.##llll#
...####.
"""
FOOT = """
.#######.
#cccccll#
#ccccclt#
.#######.
"""
EYE_OPEN = """
.####.
##11##
#11###
######
######
.####.
"""
EYE_WIDE = """
.######.
#pppppp#
#pppppp#
#pp##pp#
#pp##pp#
#pppppp#
.######.
"""
EYE_SHUT = """
......
......
......
#....#
.####.
......
"""
EYE_HAPPY = """
......
.####.
######
#....#
......
......
"""
EYE_SQUEEZE = """
##....
.###..
...###
...###
.###..
##....
"""
QUESTION = """
.#####.
#oo#oo#
#o###o#
.###oo#
..#oo#.
..#o#..
..###..
..#o#..
..###..
"""
SMILE = [[(-8, 0), (-4, 4), (0, 2), (4, 4), (8, 0)], [(8, 0), (7, -2), (10, -4)], [(4, 4), (6, 7)]]
# An open, laughing mouth, still zigzag along the top.
GRIN = [[(-8, 0), (-4, 3), (0, 1), (4, 3), (8, 0), (6, 6), (2, 9), (-2, 9), (-6, 6)]]
WOBBLE = [[(-8, 3), (-5, 1), (-2, 4), (1, 1), (4, 4), (8, 1)], [(8, 1), (10, -2)]]


def art(text: str) -> Image.Image:
    rows = text.strip("\n").split("\n")
    image = Image.new("RGBA", (max(map(len, rows)), len(rows)))
    for y, row in enumerate(rows):
        for x, key in enumerate(row):
            if key != ".":
                image.putpixel((x, y), PALETTE[KEYS[key]])
    return image


def flip(image: Image.Image) -> Image.Image:
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def body() -> Image.Image:
    """The capsule itself, without a face: coral cap, seam, glass base, and antenna."""
    image = Image.new("RGBA", (48, 64))
    # First column of the outline on each row; the right side mirrors it.
    dome = dict(zip(range(9, 20), (17, 15, 14, 13, 12, 11, 10, 10, 9, 9, 8), strict=True))
    base = {51: 9, 52: 9, 53: 10, 54: 11, 55: 12, 56: 14, 57: 17}
    edges = {y: dome.get(y, base.get(y, 8)) for y in range(9, 58)}

    def put(x: int, y: int, name: str) -> None:
        image.putpixel((x, y), PALETTE[name])

    for y, left in edges.items():
        right = 47 - left
        for x in range(left, right + 1):
            if y < 29:
                color = "coral-dark" if x > right - 3 or y == 28 else "coral"
            else:
                color = "glass" if x < left + 2 or x > right - 5 or y > 53 else "glass-light"
            put(x, y, color)
        # Thicken the outline until it meets the row above and below, so curves have no gaps.
        inner = max(left, edges.get(y - 1, 23) - 1, edges.get(y + 1, 23) - 1)
        for x in range(left, inner + 1):
            put(x, y, "plum")
            put(47 - x, y, "plum")
        if y == 29:
            for x in range(left, right + 1):
                put(x, y, "plum")
    for x, y in ((14, 13), (15, 13), (13, 14), (14, 14), (12, 15), (13, 15), (12, 16), (16, 12)):
        put(x, y, "coral-light")
    for y in range(32, 50):
        put(12, y, "glass-white")
        put(13, y, "glass-white")
    put(13, 51, "glass-white")
    put(14, 52, "glass-white")
    for x in (12, 35):
        put(x, 26, "coral-dark")
    antenna = art(".####.\n#lood#\n#oood#\n#oood#\n.#od#.\n.#od#.\n.#od#.\n.#od#.")
    image.alpha_composite(antenna, (21, 1))
    return image


def pose(
    eyes: str = EYE_OPEN,
    mouth: list[list[tuple[int, int]]] | None = None,
    arms: str = "down",
    body_dy: int = 0,
    lean: int = 0,
    feet: tuple[int, int] = (0, 0),
    lift: int = 0,
    look: tuple[int, int] = (0, 0),
    symbol: tuple[str, int, int] | None = None,
) -> Image.Image:
    cell = Image.new("RGBA", CELL)
    ox, oy = ORIGIN[0], ORIGIN[1] - lift

    def paste(part: Image.Image, x: int, y: int) -> None:
        cell.alpha_composite(part, (ox + x, oy + y))

    foot = art(FOOT)
    paste(foot, 12, 58 - feet[0])
    paste(flip(foot), 27, 58 - feet[1])
    x, y = lean, body_dy
    if arms == "down":
        arm, reach, height = art(ARM_DOWN), 3, 32
    elif arms == "up":
        arm, reach, height = art(ARM_DOWN).transpose(Image.Transpose.FLIP_TOP_BOTTOM), 3, 22
    else:
        arm, reach, height = art(ARM_OUT), 1, 32
    paste(arm, reach + x, height + y)
    paste(flip(arm), 48 - reach - arm.width + x, height + y)
    paste(body(), x, y)
    eye = art(eyes)
    gap = 8 if eye.width == 8 else 6
    left = 17 - gap // 2 + look[0] + x
    paste(eye, left, 17 + look[1] + y)
    right = flip(eye) if eyes == EYE_SQUEEZE else eye
    paste(right, 47 - 17 - gap // 2 + 1 + look[0] + x, 17 + look[1] + y)
    draw = ImageDraw.Draw(cell)
    cx, cy = ox + 23 + x, oy + 35 + y
    if mouth is None:
        draw.ellipse((cx - 3, cy, cx + 4, cy + 7), PALETTE["plum"])
    elif mouth == GRIN:
        draw.polygon([(cx + dx, cy + dy) for dx, dy in mouth[0]], PALETTE["plum"])
        draw.line((cx - 2, cy + 7, cx + 2, cy + 7), PALETTE["coral"], 2)
    else:
        for line in mouth:
            for thick in (0, 1):
                draw.line([(cx + dx, cy + dy + thick) for dx, dy in line], PALETTE["plum"], 1)
    if symbol:
        text, sx, sy = symbol
        paste(art(text), sx, sy)
    return cell


FRAMES = {
    "idle": [
        pose(mouth=SMILE),
        pose(mouth=SMILE, body_dy=1),
        pose(EYE_SHUT, SMILE, body_dy=1),
    ],
    "walk": [
        pose(mouth=SMILE, lean=-1, feet=(0, 2)),
        pose(mouth=SMILE, body_dy=1),
        pose(mouth=SMILE, lean=1, feet=(2, 0)),
        pose(mouth=SMILE, body_dy=1),
    ],
    # Balancing the cube on the antenna, wobbling, then the moment it slips.
    "drop": [
        pose(mouth=SMILE, arms="out", look=(0, -2)),
        pose(mouth=WOBBLE, arms="out", look=(1, -2), lean=1),
        pose(EYE_WIDE, None, arms="up"),
    ],
    "confused": [
        pose(mouth=WOBBLE, look=(2, -1), symbol=(QUESTION, 37, 0)),
        pose(mouth=WOBBLE, look=(2, -1), lean=1, symbol=(QUESTION, 38, -1)),
    ],
    "cheer": [
        pose(EYE_HAPPY, GRIN, body_dy=2),
        pose(EYE_HAPPY, GRIN, arms="up", lift=10),
    ],
    "poked": [
        pose(EYE_SQUEEZE, None, arms="out", body_dy=3),
        pose(EYE_SQUEEZE, GRIN, arms="out", lean=1),
    ],
}


def icon_svg(rows: list[str], colors: dict[str, str]) -> str:
    """One rectangle per horizontal run of equal pixels."""
    rects = []
    for y, row in enumerate(rows):
        x = 0
        while x < len(row):
            end = x
            while end < len(row) and row[end] == row[x]:
                end += 1
            if row[x] in colors:
                rects.append(
                    f'<rect x="{x}" y="{y}" width="{end - x}" height="1" fill="{colors[row[x]]}"/>'
                )
            x = end
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges">'
        "<title>FaultLine</title>" + "".join(rects) + "</svg>\n"
    )


def main() -> None:
    assets, data, public = SITE / "src/assets", SITE / "src/data", SITE / "public"
    for folder in (assets, data, public):
        folder.mkdir(parents=True, exist_ok=True)
    frames = [frame for group in FRAMES.values() for frame in group]
    sheet = Image.new("RGBA", (CELL[0] * len(frames), CELL[1]))
    states, start = {}, 0
    for state, group in FRAMES.items():
        states[state] = {"start": start, "count": len(group)}
        start += len(group)
    for index, frame in enumerate(frames):
        sheet.paste(frame, (index * CELL[0], 0))
    sheet.save(assets / "faulty.png", optimize=True)
    layout = {"width": CELL[0], "height": CELL[1], "frames": len(frames), "states": states}
    (data / "faulty.json").write_text(json.dumps(layout, indent=2) + "\n")

    spec = json.loads((HERE / "icons.json").read_text())
    rows = spec["icons"]["b-pill"]
    (public / "favicon.svg").write_text(icon_svg(rows, spec["palette"]))
    (assets / "logo.svg").write_text(icon_svg(rows, spec["palette"]))
    (assets / "logo-mono.svg").write_text(icon_svg(rows, {"K": "currentColor"}))
    small = Image.new("RGBA", (16, 16))
    for y, row in enumerate(rows):
        for x, key in enumerate(row):
            if key != ".":
                small.putpixel((x, y), ImageColor.getcolor(spec["palette"][key], "RGBA"))
    small.resize((32, 32), Image.Resampling.NEAREST).save(public / "favicon-32.png")
    # Phones round the corners and ignore transparency, so this one has a background.
    touch = Image.new("RGBA", (180, 180), PALETTE["paper"])
    large = small.resize((144, 144), Image.Resampling.NEAREST)
    touch.alpha_composite(large, (18, 18))
    touch.convert("RGB").save(public / "apple-touch-icon.png", optimize=True)


if __name__ == "__main__":
    main()
