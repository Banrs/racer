"""Side-by-side sheets from panels already written by render.py.

usage: python tools/rb17/sheet.py OUT.jpg [--height 420] [--width 2000] ROW [ROW ...]
ROW is "label=dir/view__panel.jpg,dir/view__panel.jpg,..." with paths relative to tools/rb17/out.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "out"


def font(size):
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("out", type=Path)
    cli.add_argument("rows", nargs="+")
    cli.add_argument("--height", type=int, default=420)
    cli.add_argument("--width", type=int, default=2000)
    cli.add_argument("--titles", default="")
    args = cli.parse_args()
    titles = [t for t in args.titles.split(",") if t]
    strips = []
    for row in args.rows:
        label, files = row.split("=", 1)
        tiles = []
        for k, name in enumerate(files.split(",")):
            im = Image.open(OUT / name).convert("RGB")
            im = im.resize((round(im.size[0] * args.height / im.size[1]), args.height), Image.LANCZOS)
            if k < len(titles):
                d = ImageDraw.Draw(im)
                f = font(18)
                box = d.textbbox((8, 6), titles[k], font=f)
                d.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=(0, 0, 0))
                d.text((8, 6), titles[k], fill=(255, 235, 120), font=f)
            tiles.append(im)
        w = sum(t.size[0] for t in tiles) + 6 * (len(tiles) - 1)
        strip = Image.new("RGB", (w, args.height + 30), (18, 20, 26))
        ImageDraw.Draw(strip).text((6, 4), label, fill=(235, 235, 240), font=font(20))
        x = 0
        for t in tiles:
            strip.paste(t, (x, 30))
            x += t.size[0] + 6
        strips.append(strip)
    W = max(s.size[0] for s in strips)
    sheet = Image.new("RGB", (W, sum(s.size[1] for s in strips) + 8 * (len(strips) - 1)), (18, 20, 26))
    y = 0
    for s in strips:
        sheet.paste(s, (0, y))
        y += s.size[1] + 8
    if sheet.size[0] > args.width:
        sheet = sheet.resize((args.width, round(sheet.size[1] * args.width / sheet.size[0])), Image.LANCZOS)
    path = args.out if args.out.is_absolute() else OUT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=91)
    print(path, sheet.size)


if __name__ == "__main__":
    main()
