"""Side-by-side north-up crops: LiDAR HD intensity (Jan 2024) | orthophoto, around a lap station.
    python sarthe_lidcmp.py <s> [half] [mpp] [flight] [npz] [src]   (npz edges drawn on both: green L, red R)"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from sarthe_sources import frame, ortho, SDATA, EPSG
from sarthe_lidar import mosaic
from sarthe_zoneview import box_at, grid, draw_line
s = int(sys.argv[1]); half = float(sys.argv[2]) if len(sys.argv) > 2 else 20
mpp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05; flight = sys.argv[4] if len(sys.argv) > 4 else '2025'
npz = sys.argv[5] if len(sys.argv) > 5 else '-'; src = sys.argv[6] if len(sys.argv) > 6 else 'osm'
E0, N0, E1, N1 = box_at(s, half, src)
fr = frame()
xs = np.arange(E0 + mpp / 2, E1, mpp); ys = np.arange(N1 - mpp / 2, N0, -mpp); X, Y = np.meshgrid(xs, ys)
a = np.clip(np.nan_to_num(mosaic(fr).sample_native(X, Y)[..., 0]) * 2.0, 0, 1)
b = np.clip(np.nan_to_num(ortho(fr, flight).sample_native(X, Y)), 0, 1)
pics = []
for arr in (np.repeat(a[..., None], 3, -1), b):
    im = Image.fromarray((arr * 255).astype(np.uint8)); dr = grid(im, E0, N0, E1, N1, mpp)
    if npz != '-':
        f = np.load(SDATA / npz)
        for k, col in (('EL', (0, 255, 0)), ('ER', (255, 40, 40))):
            draw_line(dr, fr, f[k], col, E0, N1, mpp, im.width, im.height)
    pics.append(im)
out = Image.new('RGB', (pics[0].width * 2 + 4, pics[0].height)); out.paste(pics[0], (0, 0)); out.paste(pics[1], (pics[0].width + 4, 0))
p = SDATA / 'review' / f'lid_{s}_{flight}.png'; out.save(p); print(p, out.size)
