"""Resize the photos and favicons in images/ for the web (writes atlas_demo/img/).

Usage:
  pip install pillow numpy
  python pipeline/prepare_images.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "images"
OUT = ROOT / "atlas_demo" / "img"
# file, (left, top, width) of the crop as fractions of the image width
PEOPLE = {
    "fung": ("headshot 1.jpg", (.027, 0, .94)),
    "gao": ("Fu headshot.png", (.13, .06, .735)),
    "lin": ("louise_headshot.JPEG", (0, .03, 1)),
    "tian": ("xiaolong headshot.jpeg", (.06, .01, .88)),
    "liu": ("Zixi_headshot.png", (0, .03, 1)),
    "senny": ("Senny Headshot.png", (0, .03, 1)),
}


def clean_logo(path):
    """The logo PNGs carry faint alpha noise in the background; drop it."""
    a = np.array(Image.open(path).convert("RGBA"))
    a[..., 3] = np.where(a[..., 3] < 128, 0, 255)
    return Image.fromarray(a)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in ("dark", "light"):
        im = clean_logo(SRC / f"glycobrain_favicon_{mode}mode.png")
        im = im.crop(im.getbbox())
        side = max(im.size)
        sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
        sq.resize((256, 256), Image.LANCZOS).save(OUT / f"logo-{mode}.png", optimize=True)
        sq.resize((64, 64), Image.LANCZOS).save(OUT / f"favicon-{mode}.png", optimize=True)
        sq.resize((180, 180), Image.LANCZOS).save(OUT / f"apple-touch-{mode}.png", optimize=True)

    # Co-first authors: every portrait is cropped to 4:5 around the face and saved at 480 x 600
    for name, (src, box) in PEOPLE.items():
        im = ImageOps.exif_transpose(Image.open(SRC / src)).convert("RGBA")
        bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im)
        x, y, w = (v * im.width for v in box)
        bg.convert("RGB").crop([round(v) for v in (x, y, x + w, y + w * 1.25)]).resize((480, 600), Image.LANCZOS).save(
            OUT / f"person-{name}.jpg", quality=86, optimize=True, progressive=True)

    lab = ImageOps.exif_transpose(Image.open(SRC / "IMG_5076.PNG")).convert("RGB")
    lab.thumbnail((1800, 1800), Image.LANCZOS)
    lab.save(OUT / "lab.jpg", quality=82, optimize=True, progressive=True)

    for f in sorted(OUT.iterdir()):
        print(f"{f.name:24s} {f.stat().st_size/1024:7.0f} KB")


if __name__ == "__main__":
    main()
