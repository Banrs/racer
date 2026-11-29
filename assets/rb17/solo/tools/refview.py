"""Crops of the publisher originals with native-pixel grids and optional curve overlays.

A crop at scale 1 keeps the native pixel pitch. Smaller scales are for navigation only:
measurements and comparisons are always taken from the native pixels.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent.parent
LIBRARY = HERE / "photo-library"
MANIFEST = json.loads((HERE / "reference-sources.json").read_text())
Image.MAX_IMAGE_PIXELS = 160_000_000


def photo_path(name):
    """Resolve a manifest id, file name or unique substring to the downloaded original."""
    hits = [s for s in MANIFEST["sources"] if name in s["path"] or name == s["id"]]
    if len(hits) != 1:
        raise KeyError(f"{name!r} matches {[s['id'] for s in hits]}")
    return LIBRARY / hits[0]["path"], hits[0]


@lru_cache(maxsize=4)
def photo(name):
    path, record = photo_path(name)
    image = Image.open(path).convert("RGB")
    if image.size != (record["nativeWidthPx"], record["nativeHeightPx"]):
        raise ValueError(f"{path} is not the recorded native size")
    return image


@lru_cache(maxsize=4)
def pixels(name):
    return np.asarray(photo(name))


def _font(size):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def crop(name, rect, scale=1.0, grid=0, curves=(), marks=(), gamma=1.0, base=None):
    """rect is [x0, y0, x1, y1] in native pixels. curves: (points Nx2 native, colour, width)."""
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    image = (photo(name) if base is None else base).crop((x0, y0, x1, y1))
    if gamma != 1.0:
        lut = [round(255 * (i / 255) ** gamma) for i in range(256)] * 3
        image = image.point(lut)
    if scale != 1.0:
        size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
        image = image.resize(size, Image.LANCZOS if scale < 1 else Image.NEAREST)
    draw = ImageDraw.Draw(image)

    def to_view(points):
        p = (np.asarray(points, float) - [x0, y0]) * scale
        return [tuple(q) for q in p]

    if grid:
        font = _font(13)
        for gx in range((x0 // grid + 1) * grid, x1, grid):
            u = (gx - x0) * scale
            draw.line([(u, 0), (u, image.size[1])], fill=(255, 220, 0), width=1)
            draw.text((u + 2, 2), str(gx), fill=(255, 255, 0), font=font)
        for gy in range((y0 // grid + 1) * grid, y1, grid):
            v = (gy - y0) * scale
            draw.line([(0, v), (image.size[0], v)], fill=(255, 220, 0), width=1)
            draw.text((2, v + 2), str(gy), fill=(255, 255, 0), font=font)
    for points, colour, width in curves:
        if len(points) > 1:
            draw.line(to_view(points), fill=colour, width=width, joint="curve")
    for point, colour, label in marks:
        (u, v), = to_view([point])
        draw.ellipse([u - 4, v - 4, u + 4, v + 4], outline=colour, width=2)
        if label:
            draw.text((u + 6, v - 6), label, fill=colour, font=_font(13))
    return image


def sheet(images, pad=6, background=(24, 30, 38)):
    """Lay crops left to right for side-by-side comparison at identical pixel pitch."""
    height = max(im.size[1] for im in images)
    width = sum(im.size[0] for im in images) + pad * (len(images) - 1)
    out = Image.new("RGB", (width, height), background)
    x = 0
    for im in images:
        out.paste(im, (x, 0))
        x += im.size[0] + pad
    return out


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("photo")
    cli.add_argument("rect", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--scale", type=float, default=1.0)
    cli.add_argument("--grid", type=int, default=0)
    cli.add_argument("--gamma", type=float, default=1.0)
    args = cli.parse_args()
    crop(args.photo, args.rect, args.scale, args.grid, gamma=args.gamma).save(args.output)
