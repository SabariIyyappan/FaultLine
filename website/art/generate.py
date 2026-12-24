"""Render the prompts in a spec file with FLUX.2 klein through mflux.

Run with the art environment described in ../ART.md:
    python website/art/generate.py concepts.json OUTPUT_DIR [direction ...]
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((HERE / sys.argv[1]).read_text())
    names = sys.argv[3:] or list(spec["directions"])
    for name in names:
        direction = spec["directions"][name]
        command = [
            str(Path(sys.executable).parent / "mflux-generate-flux2"),
            *("--model", "flux2-klein-4b", "-q", "4", "--steps", "4"),
            *("--width", "512", "--height", "512"),
            *("--prompt", f"{direction['prompt']} {spec['style']}"),
            *("--output", str(out / f"{name}.png")),
            "--seed",
            *map(str, direction["seeds"]),
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
