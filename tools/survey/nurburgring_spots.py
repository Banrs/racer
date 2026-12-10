"""Close-up straightened strips of chosen stations of a planform (centreline stations), DOP (registered) and LiDAR
reflectance panels, final edges drawn (green left, red right).

    python nurburgring_spots.py <npz> <name> <s0:s1> [s0:s1 ...] [--D=m] [--ppm=px]
    -> SURVEY_DATA/nurburgring/review/spots_<name>.png
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from nurburgring_sources import ND, frame
from nurburgring_strip import strip_panels


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opts = dict(a[2:].split('=') for a in sys.argv[1:] if a.startswith('--'))
    npz, name = args[0], args[1]
    f = np.load(ND / npz)
    c = f['centre']; n = len(c)
    fr = frame()
    ppm = int(opts.get('ppm', 16))
    srcs = tuple(opts.get('src', 'dopreg,refl').split(','))
    ims = []
    for r in args[2:]:
        a, b = map(int, r.split(':'))
        if b < a:
            b += n
        idx = np.arange(a, b) % n
        D = float(opts.get('D', np.ceil(max(np.nanmax(f['wl'][idx]), np.nanmax(f['wr'][idx])) + 3)))
        lines = {'L': (f['wl'], (0, 255, 0)), 'R': (-f['wr'], (255, 40, 40))}
        im = strip_panels(c, a, b, D=D, ppm=ppm, ds_px=ppm // 2, sources=srcs, lines=lines, fr=fr)
        ImageDraw.Draw(im).text((im.width - 90, 2), f'{a % n}-{b % n}', fill=(255, 0, 255))
        ims.append(im)
    W = max(i.width for i in ims); H = sum(i.height + 10 for i in ims)
    out = Image.new('RGB', (W, H), (40, 0, 40)); y = 0
    for i in ims:
        out.paste(i, (0, y)); y += i.height + 10
    p = ND / 'review' / f'spots_{name}.png'
    out.save(p); print(p, out.size)


if __name__ == '__main__':
    main()
