"""Put MATLAB's drawing of each dialog geometry beside EEGPrep's, at one scale, for a vision model.

python tools/gui_geometry/pair_images.py out/matlab out/python out/pairs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

_GAP = 24
_CAPTION = 22


def pair(matlab_png: Path, python_png: Path, pair_png: Path) -> None:
    """Write one image: EEGLAB on the left, EEGPrep on the right, each under its name."""
    images = [Image.open(matlab_png).convert("RGB"), Image.open(python_png).convert("RGB")]
    width = sum(image.width for image in images) + 3 * _GAP
    height = max(image.height for image in images) + _CAPTION + 2 * _GAP
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    x = _GAP
    for image, caption in zip(images, ("EEGLAB (MATLAB)", "EEGPrep (Python)"), strict=True):
        draw.text((x, _GAP // 2), f"{caption}, {image.width} x {image.height} pixels", fill="black")
        sheet.paste(image, (x, _GAP + _CAPTION))
        x += image.width + _GAP
    pair_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(pair_png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Put MATLAB's drawing of each dialog geometry beside EEGPrep's.")
    parser.add_argument("matlab_dir", type=Path)
    parser.add_argument("python_dir", type=Path)
    parser.add_argument("pairs_dir", type=Path)
    args = parser.parse_args()
    for matlab_png in sorted(args.matlab_dir.glob("*.png")):
        pair(matlab_png, args.python_dir / matlab_png.name, args.pairs_dir / matlab_png.name)


if __name__ == "__main__":
    main()
