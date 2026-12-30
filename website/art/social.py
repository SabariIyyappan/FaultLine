"""Draw the social preview image, public/social.png, from the site's own artwork.

python website/art/social.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SITE = Path(__file__).parent.parent
FONTS = SITE / "node_modules/@fontsource"
W, H, SCALE = 400, 210, 3  # drawn in art pixels, then enlarged
CREAM, INK, CORAL = "#fdf3df", "#231f2b", "#e8694a"


def art(name: str) -> Image.Image:
    return Image.open(SITE / f"src/assets/{name}.png").convert("RGBA")


def text(image: Image.Image, y: int, words: str, font: ImageFont.FreeTypeFont, edge: int) -> None:
    draw = ImageDraw.Draw(image)
    if edge:
        for depth, color in ((edge * 3, INK), (edge * 2, CORAL)):
            draw.text(
                (600, y + depth), words, color, font, "mt", stroke_width=edge, stroke_fill=INK
            )
    draw.text(
        (600, y), words, CREAM if edge else INK, font, "mt", stroke_width=edge, stroke_fill=INK
    )


def main() -> None:
    scene = Image.new("RGBA", (W, H), "#d3eee6")
    ImageDraw.Draw(scene).rectangle((0, 0, W, 60), fill="#bfe6ea")
    for name, bottom in (("mountains", 48), ("hills", 34), ("meadow", 16), ("ground", -20)):
        layer = art(name)
        scene.alpha_composite(
            layer.crop((120, 0, 120 + W, layer.height)), (0, H - bottom - layer.height)
        )
    scene.alpha_composite(art("faulty").crop((0, 0, 64, 80)), (130, H - 32 - 76))
    scene.alpha_composite(art("capsule"), (212, H - 52 - 36))

    image = scene.convert("RGB").resize((W * SCALE, H * SCALE), Image.Resampling.NEAREST)
    pixel = FONTS / "pixelify-sans/files/pixelify-sans-latin-700-normal.woff"
    plex = FONTS / "ibm-plex-sans/files/ibm-plex-sans-latin-600-normal.woff"
    text(image, 40, "FAULTLINE", ImageFont.truetype(str(pixel), 170), 5)
    text(image, 235, "Replay the robot failure that vanished", ImageFont.truetype(str(plex), 42), 0)
    image.save(SITE / "public/social.png", optimize=True)


if __name__ == "__main__":
    main()
