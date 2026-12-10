"""Run-off review sheet: the photo strip beside the game's run-off bands, for checking the run-off by eye.

    python runoff_review.py <L|R> <s0> <s1> [e1=40] [flight=2026] [--inv]

Rows are lap stations (0.5 m, travel upwards), columns e from 0 (white-line centre) to e1 at 4 px/m... 16 px/m across,
4 px/m along. Panels: the photo (flight), then the bands from src/assets/spa_sections.bin (surface colours, paint
drawn over paved), or with --inv the bands built from anchors/spa_runoff_inventory.json. The barrier line (the run
width) is drawn in magenta. -> SURVEY_DATA/spa/review/runoff_<side>_<s0>_<s1>.png
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import export_survey as X
from common import DATA

REPO = Path(__file__).resolve().parents[2]
SURF_RGB = {X.SURF_GRASS: (60, 140, 50), X.SURF_GRAVEL: (215, 195, 140), X.SURF_RUNOFF: (95, 95, 98), X.SURF_KERB: (200, 40, 40)}
PAINT_RGB = {1: (245, 245, 245), 2: (200, 30, 25), 3: (240, 200, 0), 4: (20, 120, 80), 5: (20, 60, 160)}
PX_E, PX_S = 16, 4


def decode(runs, ncell, fill):
    out = np.full(ncell, fill, np.int16)
    start = 0
    for j in range(0, len(runs), 2):
        end = X.cell_end(runs[j])
        out[start:min(end, ncell)] = runs[j + 1]
        start = end
    return out


def band_image(rows, side, s0, s1, e1, step):
    k = 0 if side == 'L' else 1
    st = np.arange(s0, s1, 1.0 / PX_S)
    ee = np.arange(0, e1, 1.0 / PX_E)
    img = np.zeros((len(st), len(ee), 3), np.uint8)
    wall = np.zeros(len(st))
    n = len(rows)
    for r, s in enumerate(st):
        row = rows[int(round(s)) % n]
        ncell = int(np.ceil(e1 / step)) + 1
        surf = decode(row[2 + k], ncell, X.SURF_GRASS)
        paint = decode(row[4 + k], ncell, 0) if len(row) > 4 else np.zeros(ncell, int)
        c = np.minimum((ee / step).astype(int), ncell - 1)
        col = np.array([SURF_RGB.get(int(v), (255, 0, 255)) for v in surf])[c]
        p = paint[c]
        for code, rgb in PAINT_RGB.items():
            col[p == code] = rgb
        beyond = ee >= row[k]
        col[beyond] = (col[beyond] * 0.35).astype(np.uint8)
        img[r] = col
        wall[r] = row[k]
    return img, wall


def main(side, s0, s1, e1=40.0, flight='2026', inv=False):
    Xs = np.load(DATA / 'spa' / 'strips_lap.npz')
    if inv:
        import runoff_inventory as RI
        rows = RI.sections_from_inventory()
        step = RI.STEP
    else:
        rows = json.loads(zlib.decompress((REPO / 'src' / 'assets' / 'spa_sections.bin').read_bytes(), -15))
        layout = (REPO / 'src' / 'world' / 'circuits' / 'spa_layout.js').read_text(encoding='utf-8')
        step = float(layout.split('SPA_BAND_STEP = ')[1].split(';')[0])
    s, e = Xs['s'], Xs['e']
    st = np.arange(s0, s1, 1.0 / PX_S)
    ee = np.arange(0, e1, 1.0 / PX_E)
    ri = np.clip(np.round(np.interp(st, s, np.arange(len(s)))).astype(int), 0, len(s) - 1)
    ci = np.clip(np.round(np.interp(ee, e, np.arange(len(e)))).astype(int), 0, len(e) - 1)
    photo = Xs[f'{flight}{side}'][ri][:, ci]
    if photo.shape[-1] == 1:
        photo = np.repeat(photo, 3, -1)
    bands, wall = band_image(rows, side, s0, s1, e1, step)
    sep = np.full((len(st), 6, 3), 255, np.uint8)
    img = np.concatenate([photo, sep, bands], 1)[::-1]
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    W = len(ee)
    for r in range(len(st)):
        x = int(wall[len(st) - 1 - r] * PX_E)
        if x < W:
            for off in (0, W + 6):
                im.putpixel((off + x, r), (255, 0, 255))
    for k in range(int(np.ceil(s0 / 10) * 10), int(s1), 10):
        y = int((s1 - k) * PX_S)
        dr.line([(0, y), (8, y)], fill=(255, 255, 0))
        dr.text((10, y - 6), str(k), fill=(255, 255, 0))
    for k in range(0, int(e1) + 1, 5):
        for off in (0, W + 6):
            dr.line([(off + k * PX_E, 0), (off + k * PX_E, 4)], fill=(255, 255, 0))
            dr.text((off + k * PX_E + 1, 4), str(k), fill=(255, 255, 0))
    out = DATA / 'spa' / 'review' / f'runoff_{side}_{int(s0)}_{int(s1)}{"_inv" if inv else ""}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print(out, im.size)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    main(a[0], float(a[1]), float(a[2]), float(a[3]) if len(a) > 3 else 40.0, a[4] if len(a) > 4 else '2026',
         '--inv' in sys.argv)
