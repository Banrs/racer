"""Contact sheets of straightened strips along a planform's centreline with its final edges (green left, red right),
DOP20 2023 and LiDAR 2025 reflectance panels one above the other for every segment.

    python nurburgring_review.py <npz> [s0 s1] [L] [per] [sources] [--ppm=12] [--dspx=6] [--tag=name]
      -> SURVEY_DATA/nurburgring/review/<npz stem>[_tag]/sheet_XXXXX.png
L m per strip, per strips per sheet; ppm pixels per metre across, dspx pixels per metre along.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from nurburgring_sources import ND, frame
from nurburgring_strip import strip_panels


def main():
    opt = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--'))
    sys.argv = [a for a in sys.argv if not a.startswith('--')]
    ppm = int(opt.get('ppm', 12)); dspx = int(opt.get('dspx', 6))
    npz = sys.argv[1]
    f = np.load(ND / npz)
    c = f['centre']; n = len(c)
    s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    s1 = int(sys.argv[3]) if len(sys.argv) > 3 else n
    L = int(sys.argv[4]) if len(sys.argv) > 4 else 120
    per = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    srcs = tuple((sys.argv[6] if len(sys.argv) > 6 else 'dop,refl').split(','))
    out_dir = ND / 'review' / (Path(npz).stem + (f"_{opt['tag']}" if 'tag' in opt else ''))
    out_dir.mkdir(parents=True, exist_ok=True)
    fr = frame()
    starts = list(range(s0, s1, L))
    for sh in range(0, len(starts), per):
        ims = []
        for a in starts[sh:sh + per]:
            idx = np.arange(a, a + L) % n
            D = float(np.ceil(max(7.0, np.nanmax(f['wl'][idx]) + 2.5, np.nanmax(f['wr'][idx]) + 2.5)))
            lines = {'L': (f['wl'], (0, 255, 0)), 'R': (-f['wr'], (255, 40, 40))}
            ims.append(strip_panels(c, a, a + L, D=D, ppm=ppm, ds_px=dspx, sources=srcs, lines=lines, fr=fr))
        W = max(i.width for i in ims); H = sum(i.height + 10 for i in ims)
        out = Image.new('RGB', (W, H), (40, 0, 40)); y = 0
        for i in ims:
            out.paste(i, (0, y)); y += i.height + 10
        p = out_dir / f'sheet_{starts[sh]:05d}.png'
        out.save(p); print(p, out.size, flush=True)


if __name__ == '__main__':
    main()
