"""Turn chosen images into 64 px transparent sprites with xpixel-flux2.

    python website/art/make_sprites.py WORK_DIR a-belly=12 b-pill=23 bush=61:28

A number after the colon sets another size for the long side.
Uses only weights that are already downloaded, at the revision pinned below.
"""

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image, ImageChops, ImageDraw
from xpixel.pipeline_mlx import XPixelMLXPipeline

REPO = "rhinoc/xpixel-flux2"
REVISION = "aa051a632a721bef73031634c2423ac435764324"
KEY = (255, 0, 255)


def cut_out(image: Image.Image) -> Image.Image:
    """Make the flat background transparent, starting from the four corners."""
    flat = image.convert("RGB")
    right, bottom = flat.width - 1, flat.height - 1
    for corner in ((0, 0), (right, 0), (0, bottom), (right, bottom)):
        ImageDraw.floodfill(flat, corner, KEY, thresh=60)
    difference = ImageChops.difference(flat, Image.new("RGB", flat.size, KEY)).convert("L")
    result = image.convert("RGBA")
    result.putalpha(difference.point(lambda value: 255 if value else 0))
    # Leave a margin so the converter has room to draw the outline.
    left, top, right, bottom = result.getchannel("A").getbbox()
    return result.crop((left - 12, top - 12, right + 12, bottom + 12))


def main() -> None:
    work = Path(sys.argv[1])
    (work / "sprites").mkdir(exist_ok=True)
    pipeline = XPixelMLXPipeline(
        quantized_mlx_path=hf_hub_download(
            REPO, "mlx_4bit_v8_5_1.safetensors", revision=REVISION, local_files_only=True
        ),
        prompt_cache_path=hf_hub_download(
            REPO, "prompt_cache_128.pt", revision=REVISION, local_files_only=True
        ),
        local_files_only=True,
    )
    for pick in sys.argv[2:]:
        name, choice = pick.split("=")
        seed, _, size = choice.partition(":")
        concept = Image.open(work / "concepts" / f"{name}_seed_{seed}.png")
        result = pipeline.pixelate(
            cut_out(concept), target_long=int(size or 64), outline_mode=3, seed=42
        )
        result.image.save(work / "sprites" / f"{name}-body.png")
        print(name, result.image.size, f"{result.elapsed_sec}s", f"purity {result.purity_rgb:.3f}")


if __name__ == "__main__":
    main()
