"""Cross-section review: track-aligned orthophoto strip above the measured height section, per station.

Usage: python review_section.py <out.png> [flight] name=s [name=s ...]
The strip runs along the track (travel up the page, left side on the left), +-12 m around the station; the plot
below shares its lateral axis. Black = surface fit, grey dots = MNT 2021-22 lanes, blue = MNT 2021-22 section,
orange = MNT 2013-14 (+epoch offset), green = MNS 2021-22. Heights relative to the fitted centre.
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import DATA, tangents_closed
from spa_sources import frame, ortho


def main(out, flight, items):
    fr = frame(); o = ortho(fr, 'ortho' + flight)
    S = np.load(DATA / 'spa' / 'surface.npz'); X = np.load(DATA / 'spa' / 'sections.npz')
    c, wl, wr, F, off, z21 = S['centre'], S['wl'], S['wr'], S['F21'], S['off'], S['z21']
    offs = S['offs']; e = X['e']
    n = len(c); t, nv = tangents_closed(c)
    cols = 3; rows = (len(items) + cols - 1) // cols
    fig = plt.figure(figsize=(8 * cols, 9 * rows))
    for k, (name, s) in enumerate(items):
        dmax = max(wl[s], wr[s]) + 22
        A = np.arange(-12, 12.01, 0.1); D = np.arange(-dmax, dmax + 0.01, 0.1)
        idx = (s + np.round(A).astype(int)) % n
        frac = A - np.round(A)
        base = c[idx] + t[idx] * frac[:, None]
        P = base[:, None, :] + nv[idx][:, None, :] * D[None, :, None]
        img = np.clip(np.nan_to_num(o.sample(P[..., 0], P[..., 1])), 0, 1)[::-1, ::-1]   # travel up, left on left
        ax1 = fig.add_subplot(rows * 2, cols, (k // cols) * 2 * cols + k % cols + 1)
        ax1.imshow(img, extent=(-dmax, dmax, -12, 12), aspect='equal')
        ax1.axhline(0, color='m', lw=.6)
        for w in (wl[s], -wr[s]):
            ax1.axvline(-w, color='y', lw=.5, ls=':')
        ax1.set_title(f'{name}  s={s}', fontsize=10); ax1.set_xticks([])
        ax2 = fig.add_subplot(rows * 2, cols, (k // cols) * 2 * cols + cols + k % cols + 1)
        z0 = F[s, 8]
        ax2.plot(-off[s], F[s] - z0, 'k-', lw=1.5)
        ax2.plot(-off[s], z21[s] - z0, '.', color='0.5')
        ax2.plot(-(wl[s] + e), X['t21L'][s] - z0, '-', color='tab:blue', lw=.8)
        ax2.plot(wr[s] + e, X['t21R'][s] - z0, '-', color='tab:blue', lw=.8)
        ax2.plot(-(wl[s] + e), X['t13L'][s] + offs[s] - z0, '-', color='tab:orange', lw=.6)
        ax2.plot(wr[s] + e, X['t13R'][s] + offs[s] - z0, '-', color='tab:orange', lw=.6)
        ax2.plot(-(wl[s] + e), X['s21L'][s] - z0, '-', color='tab:green', lw=.5)
        ax2.plot(wr[s] + e, X['s21R'][s] - z0, '-', color='tab:green', lw=.5)
        lo = np.nanmin(np.r_[X['t21L'][s], X['t21R'][s]]) - z0; hi = np.nanmax(np.r_[X['t21L'][s], X['t21R'][s]]) - z0
        ax2.set_ylim(min(lo, -1) - .3, min(max(hi, 1) + 1.5, 8))
        ax2.set_xlim(-dmax, dmax); ax2.grid(alpha=.3)
        for w in (wl[s], -wr[s]):
            ax2.axvline(-w, color='y', lw=.6, ls=':')
        ax2.set_xlabel('<- left   lateral (m)   right ->', fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=70)


if __name__ == '__main__':
    args = sys.argv[2:]
    flight = '2024'
    if args and '=' not in args[0]:
        flight, args = args[0], args[1:]
    main(sys.argv[1], flight, [(a.split('=')[0], int(a.split('=')[1])) for a in args])
