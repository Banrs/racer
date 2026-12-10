"""North-up gridded crop of a station range: python sarthe_range.py <s0> <s1> [mpp] [flight] [npz|-] [src: osm|npz] [margin]
The box covers the stations s0..s1 of the OSM lap (or of the npz centre/ref) plus a margin (default 15 m)."""
import sys
import numpy as np
from sarthe_sources import frame, osm_lap, SDATA, EPSG
from sarthe_zoneview import main
s0, s1 = int(sys.argv[1]), int(sys.argv[2])
mpp = sys.argv[3] if len(sys.argv) > 3 else '0.1'; flight = sys.argv[4] if len(sys.argv) > 4 else '2025'
npz = sys.argv[5] if len(sys.argv) > 5 else '-'; src = sys.argv[6] if len(sys.argv) > 6 else 'osm'
mg = float(sys.argv[7]) if len(sys.argv) > 7 else 15.0
fr = frame()
if src == 'osm':
    c, _ = osm_lap(fr)
else:
    f = np.load(SDATA / src); c = f['centre'] if 'centre' in f else f['ref']
idx = np.arange(s0, s1 + 1) % len(c)
E, N = fr.native(EPSG, c[idx, 0], c[idx, 1])
main(['', f'r{s0}_{s1}', f'{E.min() - mg:.1f}', f'{N.min() - mg:.1f}', f'{E.max() + mg:.1f}', f'{N.max() + mg:.1f}',
      mpp, flight, npz, 'osm'])
