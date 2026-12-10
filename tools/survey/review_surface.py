"""Review sheet for a surveyed road surface: elevation, gradient, short-wave profile and cross slope, two epochs.

Usage: python review_surface.py <surface.npz> <out.png> [label=s ...]
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import circular_smooth


def main(path, out, labels):
    S = np.load(path)
    F, F13, off = S['F21'], S['F13'], S['off']
    n = len(F)
    s = np.arange(n)
    dz = circular_smooth(F[:, 8] - F13[:, 8], 200)
    zc, zc13 = F[:, 8], F13[:, 8] + dz
    bp = lambda z: z - circular_smooth(z, 60 / 2.355)

    def xs(G):
        r = []
        for lanes in (slice(8, 17), slice(0, 9)):
            d = np.abs(off[:, lanes]); z = G[:, lanes] - G[:, 8:9]
            r.append(100 * (d * z).sum(1) / (d * d).sum(1))
        return r
    xl, xr = xs(F); xl13, xr13 = xs(F13)

    fig, ax = plt.subplots(5, 1, figsize=(22, 17), sharex=True)
    ax[0].plot(s, zc, 'k', lw=1, label='2021-22'); ax[0].plot(s, zc13, 'r', lw=.6, label='2013-14 (+offset)')
    ax[0].set_ylabel('centre z (m)')
    ax[1].plot(s, 100 * np.gradient(zc), 'k', lw=1); ax[1].plot(s, 100 * np.gradient(zc13), 'r', lw=.6)
    ax[1].set_ylabel('gradient %')
    ax[2].plot(s, bp(zc), 'k', lw=1); ax[2].plot(s, bp(zc13), 'r', lw=.6)
    ax[2].plot(s, S['z21'][:, 8] - circular_smooth(zc, 60 / 2.355), '.', color='0.6', ms=1)
    ax[2].set_ylabel('z minus 60 m smooth (m)')
    ax[3].plot(s, xl, 'b', lw=1, label='left 2021'); ax[3].plot(s, xl13, 'c', lw=.6, label='left 2013')
    ax[3].plot(s, xr, 'm', lw=1, label='right 2021'); ax[3].plot(s, xr13, color='orange', lw=.6, label='right 2013')
    ax[3].set_ylabel('cross slope % (+ = edge higher)')
    ax[4].semilogy(s, S['wave21'], 'k', lw=1); ax[4].set_ylabel('fit wavelength (m)')
    for a in ax:
        a.grid(alpha=.3)
        for nm, st in labels:
            a.axvline(st, color='g', lw=.5)
    for nm, st in labels:
        ax[0].text(st, ax[0].get_ylim()[1], nm, rotation=90, va='top', fontsize=8, color='g')
    ax[0].legend(); ax[3].legend(ncol=4)
    ax[-1].set_xlabel('station (m)')
    fig.tight_layout(); fig.savefig(out, dpi=80)


if __name__ == '__main__':
    labs = [(a.split('=')[0], int(a.split('=')[1])) for a in sys.argv[3:]]
    main(sys.argv[1], sys.argv[2], labs)
