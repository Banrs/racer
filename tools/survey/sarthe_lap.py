"""Circuit de la Sarthe: the game lap (SURVEY_DATA/sarthe/lap.npz) from the planform (planform.npz), station 0 on the
control line.

Control line: the chequered finish line beside race control (sarthe_sources.ORIGIN, the local frame's origin): the
half-maximum mid-line of the ~1 m painted band, at the middle of the track between the two white edge lines, read on
the 2025 orthophoto. It is the traditional finish line, the timing line of the 24 Hours (the 2018 start line, a plain
white line, lies 143 m further on). s0_index is the fractional planform station whose centre point is nearest the
origin; the report gives how far the centreline passes from it.

    python sarthe_lap.py          -> SURVEY_DATA/sarthe/lap.npz (centre, wl, wr, C0, s0_index, L, ds)
"""
import numpy as np

import lap
from common import tangents_closed
from sarthe_sources import SDATA

OFFICIAL_M = 13626.0


def control_index(c, p=(0.0, 0.0)):
    """Fractional index of the closed polyline c nearest point p, and the distance."""
    p = np.asarray(p, float)
    A = c; B = np.roll(c, -1, 0); AB = B - A
    t = np.clip(((p - A) * AB).sum(1) / np.maximum((AB ** 2).sum(1), 1e-12), 0, 1)
    d = np.hypot(*(A + t[:, None] * AB - p).T)
    k = int(np.argmin(d))
    return (k + t[k]) % len(c), float(d[k])


def run():
    P = np.load(SDATA / 'planform.npz')
    s0, d = control_index(P['centre'])
    out = lap.build(P, s0)
    C0 = out['C0']
    t, nv = tangents_closed(out['centre'])
    lat = float(-C0 @ nv[0])                     # origin's offset from lap station 0 along the normal (left +)
    along = float(-C0 @ t[0])
    print(f'control line: planform index {s0:.4f}; centreline passes {d * 100:.1f} cm from the finish-line centre')
    print(f'lap station 0 (C0) = ({C0[0]:+.3f}, {C0[1]:+.3f}) m: {np.hypot(*C0) * 100:.1f} cm from the origin '
          f'(along {along * 100:+.1f} cm, across {lat * 100:+.1f} cm)')
    print(f'lap length {out["L"]:.1f} m (official {OFFICIAL_M:.0f} m, {out["L"] - OFFICIAL_M:+.1f} m), n {len(out["centre"])}, '
          f'ds {out["ds"]:.6f} m')
    w = out['wl'] + out['wr']
    print(f'width at station 0: {out["wl"][0]:.2f} + {out["wr"][0]:.2f} m; lap width median {np.median(w):.2f}, '
          f'range {w.min():.2f}-{w.max():.2f} m')
    np.savez(SDATA / 'lap.npz', centre=out['centre'], wl=out['wl'], wr=out['wr'], C0=C0, s0_index=out['s0_index'],
             L=out['L'], ds=out['ds'])
    print('written', SDATA / 'lap.npz')


if __name__ == '__main__':
    run()
