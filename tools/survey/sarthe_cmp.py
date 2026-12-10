"""Side-by-side north-up crops of the co-registered flights (2025 | 2022 | 2019 [| LiDAR intensity]) around a station,
with planform edges (green L, red R) and the centre (magenta).
    python sarthe_cmp.py <s> [half] [mpp] [npz] [--lidar] [--raw]   (--raw: flights without the shift fields)"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from sarthe_sources import frame, ortho, SDATA, EPSG
from sarthe_register import shifted_sampler
from sarthe_zoneview import box_at, grid, draw_line
args = [a for a in sys.argv[1:] if not a.startswith('--')]
s = int(args[0]); half = float(args[1]) if len(args) > 1 else 12
mpp = float(args[2]) if len(args) > 2 else 0.04; npz = args[3] if len(args) > 3 else 'planform.npz'
E0, N0, E1, N1 = box_at(s, half, npz)
fr = frame()
xs = np.arange(E0 + mpp / 2, E1, mpp); ys = np.arange(N1 - mpp / 2, N0, -mpp); X, Y = np.meshgrid(xs, ys)
x, y = fr.local(EPSG, X, Y)
srcs = [(fl, (ortho(fr, fl).sample if '--raw' in sys.argv else shifted_sampler(fr, fl))) for fl in ('2025', '2022', '2019')]
if '--lidar' in sys.argv:
    from sarthe_lidar import mosaic
    m = mosaic(fr)
    srcs.append(('lidar', lambda a, b: np.repeat(np.clip(m.sample(a, b) * 2.0, 0, 1), 3, -1)))
f = np.load(SDATA / npz)
pics = []
for nm, smp in srcs:
    a = np.clip(np.nan_to_num(smp(x, y)), 0, 1)
    im = Image.fromarray((a * 255).astype(np.uint8)); dr = grid(im, E0, N0, E1, N1, mpp)
    for k, col in (('EL', (0, 255, 0)), ('ER', (255, 40, 40))):
        draw_line(dr, fr, f[k], col, E0, N1, mpp, im.width, im.height)
    if 'centre' in f:
        draw_line(dr, fr, f['centre'], (255, 0, 255), E0, N1, mpp, im.width, im.height, every=10)
    dr.text((4, im.height - 14), nm, fill=(255, 255, 255))
    pics.append(im)
W = pics[0].width
out = Image.new('RGB', (W * len(pics) + 4 * (len(pics) - 1), pics[0].height))
for k, p in enumerate(pics):
    out.paste(p, (k * (W + 4), 0))
p = SDATA / 'review' / f'cmp_{s}.png'; out.save(p); print(p, out.size)
