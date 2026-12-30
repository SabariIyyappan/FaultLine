"""Cut the filmed takes into a short, silent clip for the website and the README.

    .faultline/venvs/libero/bin/python website/scripts/edit_clip.py .faultline/art/film

Writes the clip and a poster in both themes to src/assets, the README's GIF to docs/assets, and
the facts the page quotes to src/data/clip.json. Every take plays from step 0 at the same speed, so
the three pictures stay in step.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

SITE = Path(__file__).parent.parent
FONTS = SITE / "node_modules/@fontsource"
W, H, FPS = 1280, 720, 30
CONTROL_HZ = 20  # LIBERO's control rate: 20 steps are one second of robot time
SPEED = 3
GIF_WIDTH, GIF_EVERY = 800, 3  # ten frames a second


class Theme(NamedTuple):
    """The site's colours, as in src/styles/global.css."""

    paper: str
    ink: str
    muted: str
    line: str
    coral: str
    green: str


THEMES = {
    "light": Theme("#fbf8f2", "#231f2b", "#625c6b", "#ddd6ca", "#b3452c", "#35703a"),
    "dark": Theme("#1b1820", "#f3eee6", "#b3abbd", "#3b3545", "#f0906f", "#9fdcb4"),
}


def sans(size: int, weight: int = 600) -> ImageFont.FreeTypeFont:
    path = FONTS / f"ibm-plex-sans/files/ibm-plex-sans-latin-{weight}-normal.woff"
    return ImageFont.truetype(str(path), size)


def mono(size: int) -> ImageFont.FreeTypeFont:
    path = FONTS / "ibm-plex-mono/files/ibm-plex-mono-latin-600-normal.woff"
    return ImageFont.truetype(str(path), size)


class Clip:
    def __init__(self, film: Path, out: Path, theme: Theme) -> None:
        self.theme = theme
        self.gif: list[Image.Image] = []
        self.takes = json.loads((film / "takes.json").read_text())
        self.folder = film / self.takes["capsule"]
        icon = Image.open(SITE / "public/apple-touch-icon.png").convert("RGB")
        self.logo = Image.new("RGB", icon.size, self.theme.paper)
        # The touch icon has a coloured background; keep only the pixels that differ from it.
        difference = ImageChops.difference(icon, Image.new("RGB", icon.size, icon.getpixel((0, 0))))
        self.logo.paste(icon, mask=difference.convert("L").point(lambda v: 255 if v else 0))
        self.video = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
        self.count = 0

    def write(self, image: Image.Image, frames: int = 1) -> None:
        pixels = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        for _ in range(frames):
            if self.count % GIF_EVERY == 0:
                self.gif.append(image.resize((GIF_WIDTH, GIF_WIDTH * H // W)))
            self.video.write(pixels)
            self.count += 1

    def picture(self, label: str, step: int, size: int) -> Image.Image:
        frame = Image.open(self.folder / label / f"{step:04d}.jpg")
        return frame.resize((size, size), Image.Resampling.LANCZOS)

    def page(self, title: str, note: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        image = Image.new("RGB", (W, H), self.theme.paper)
        draw = ImageDraw.Draw(image)
        draw.text((40, 34), title, self.theme.ink, sans(40, 700))
        draw.text((40, 90), note, self.theme.muted, sans(22, 400))
        return image, draw

    def panel(self, image: Image.Image, x: int, y: int, size: int, take: str, step: int) -> None:
        """One take at `step`, frozen on its last frame with its outcome once it has ended."""
        info = self.info(take)
        ended = step >= info["steps"] - 1
        image.paste(self.picture(take, min(step, info["steps"] - 1), size), (x, y))
        draw = ImageDraw.Draw(image)
        color = self.theme.green if info["success"] else self.theme.coral
        draw.rectangle(
            (x - 1, y - 1, x + size, y + size), outline=color if ended else self.theme.line, width=4
        )
        text = "running" if not ended else "SUCCEEDED" if info["success"] else "FAILED: TIMED OUT"
        draw.text((x, y + size + 48), text, color if ended else self.theme.muted, mono(20))

    def info(self, take: str) -> dict:
        if take == "original":
            return self.takes["original"]
        if take == "capsule":
            return self.takes["rerun"]
        return next(t for t in self.takes["attempts"] if t["label"] == take)

    def bar(self, draw: ImageDraw.ImageDraw, step: int, total: int) -> None:
        draw.rectangle((40, 680, W - 40, 684), fill=self.theme.line)
        draw.rectangle((40, 680, 40 + (W - 80) * (step + 1) // total, 684), fill=self.theme.coral)
        draw.text((40, 650), f"step {step + 1}/{total}", self.theme.muted, mono(16))
        draw.text((W - 40, 650), f"{SPEED}x speed", self.theme.muted, mono(16), anchor="ra")

    def steps(self, total: int, speed: int) -> range | list[int]:
        frames = round(total / (CONTROL_HZ * speed) * FPS)
        return [min(total - 1, i * total // frames) for i in range(frames)] + [total - 1]


def cut(film: Path, name: str) -> Clip:
    theme = THEMES[name]
    clip = Clip(film, SITE / f"src/assets/clip-{name}.mp4", theme)
    takes, shown = clip.takes, clip.takes["shown"]
    attempts = takes["attempts"]
    vanished = sum(take["success"] for take in attempts)
    exact = takes["rerun"]["level"] == "exact_execution_replay"
    total = takes["original"]["steps"]
    panels = [
        ("original", "Original failure"),
        (shown, "Rerun from the seed"),
        ("capsule", "Rerun from the capsule"),
    ]
    size, gap = 384, 24

    task = takes["instruction"]
    note = f"SmolVLA on LIBERO: “{task}”"
    poster_step = clip.info(shown)["steps"] - 1  # the moment the seed rerun succeeds
    for step in clip.steps(total, SPEED):
        image, draw = clip.page("Same robot. Same seed. Different ending.", note)
        for i, (take, title) in enumerate(panels):
            x = 40 + i * (size + gap)
            clip.panel(image, x, 150, size, take, step)
            draw.text((x, 150 + size + 14), title, theme.ink, sans(24))
        clip.bar(draw, step, total)
        clip.write(image)
        if step >= poster_step:
            image.save(SITE / f"src/assets/clip-{name}.jpg", quality=82)
            poster_step = total
    clip.write(image, int(1.5 * FPS))

    lines = [
        (
            f"From the seed, the failure vanished in {vanished} of {len(attempts)} reruns.",
            theme.ink,
        ),
        (
            "From the capsule, it came back" + (" exactly, at every step." if exact else "."),
            theme.coral,
        ),
    ]
    image = Image.new("RGB", (W, H), theme.paper)
    draw = ImageDraw.Draw(image)
    for i, (text, color) in enumerate(lines):
        draw.text((W // 2, 300 + i * 64), text, color, sans(40, 700), anchor="mm")
    if len(takes["passedOver"]) == 1:
        text = f"Second failure tried. The first did not vanish in {len(attempts)} reruns."
        draw.text((W // 2, 450), text, theme.muted, sans(24, 400), anchor="mm")
    clip.write(image, 4 * FPS)

    image = Image.new("RGB", (W, H), theme.paper)
    draw = ImageDraw.Draw(image)
    logo = clip.logo.resize((180, 180), Image.Resampling.NEAREST)
    image.paste(logo, ((W - 180) // 2, 150))
    draw.text((W // 2, 390), "FaultLine", theme.ink, sans(64, 700), anchor="mm")
    draw.text(
        (W // 2, 460),
        "Replayable failure capsules for robot policies",
        theme.muted,
        sans(28, 400),
        "mm",
    )
    draw.text((W // 2, 530), "github.com/SabariIyyappan/FaultLine", theme.coral, mono(24), "mm")
    clip.write(image, 3 * FPS)
    clip.video.release()
    return clip


def main() -> None:
    film = Path(sys.argv[1])
    clips = {name: cut(film, name) for name in THEMES}
    readme = SITE.parent / "docs/assets/faultline-clip.gif"
    readme.parent.mkdir(exist_ok=True)
    # One palette for every frame, so still areas do not flicker and compress well.
    frames = clips["light"].gif
    sample = Image.new("RGB", (GIF_WIDTH, frames[0].height * 3))
    for i, frame in enumerate((frames[10], frames[60], frames[-1])):
        sample.paste(frame, (0, i * frame.height))
    palette = sample.quantize(128)
    first, *rest = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    first.save(readme, save_all=True, append_images=rest, duration=100, loop=0, optimize=True)

    takes = clips["light"].takes
    facts = {
        "capsule": takes["capsule"],
        "seed": takes["seed"],
        "instruction": takes["instruction"],
        "passedOver": len(takes["passedOver"]),
        "attempts": len(takes["attempts"]),
        "vanished": sum(take["success"] for take in takes["attempts"]),
        "rerunLevel": takes["rerun"]["level"],
    }
    (SITE / "src/data/clip.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(facts)


if __name__ == "__main__":
    main()
