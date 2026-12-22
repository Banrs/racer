#!/usr/bin/env python3
"""Scales the studio photographs that have a calibrated camera (cameras.json) for the review page.

usage: python3 tools/rb17/preview/photos.py FOLDER_OF_ORIGINALS [OUT] [--width 7200]

Writes NNN.webp and NNN.thumb.webp to OUT, by default research_notes/rb17-review/photos, which git ignores.
The photographs belong to their publisher: keep them, and any page built with them, on this computer.
"""
import argparse
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Image.MAX_IMAGE_PIXELS = None

p = argparse.ArgumentParser()
p.add_argument('source', type=Path)
p.add_argument('out', type=Path, nargs='?', default=ROOT / 'research_notes' / 'rb17-review' / 'photos')
p.add_argument('--width', type=int, default=7200, help='longer side in pixels')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
for cam in json.loads((HERE / 'cameras.json').read_text()):
    name, size = cam['id'], tuple(cam['size'])
    found = [f for f in sorted(a.source.glob(f'*_{name}*.jpg')) if abs(Image.open(f).size[0] - size[0]) < 3]
    if len(found) != 1:
        raise SystemExit(f'{name}: {len(found)} files of {size[0]} x {size[1]} px in {a.source}')
    im = Image.open(found[0]).convert('RGB')
    k = a.width / max(size)
    im.resize((round(size[0] * k), round(size[1] * k)), Image.LANCZOS).save(a.out / f'{name}.webp', quality=78, method=6)
    t = im.resize((round(size[0] * 168 / size[1]), 168) if size[0] > size[1] else (168, round(size[1] * 168 / size[0])), Image.LANCZOS)
    x, y = (t.size[0] - 264) // 2, (t.size[1] - 148) // 2
    t = t.crop((max(0, x), y, max(0, x) + min(264, t.size[0]), y + 148))
    t.save(a.out / f'{name}.thumb.webp', quality=70, method=6)
    print(name, found[0].name, f'{(a.out / f"{name}.webp").stat().st_size / 1e3:.0f} kB')
