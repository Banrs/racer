"""Spa-Francorchamps: lateral terrain sections beyond each road edge (kerbs, verges, run-off, barriers).

Samples MNT 2021-22, MNT 2013-14 and MNS 2021-22 from 4 m inside each edge to REACH beyond it, every 0.25 m,
along the normals of the game lap (lap.npz).  -> SURVEY_DATA/spa/sections.npz
"""
import numpy as np

import surface
from common import DATA
from spa_sources import frame
from spa_surface import grid_sampler

REACH = 40.0
E = np.arange(-4.0, REACH + 1e-9, 0.25)


def run():
    fr = frame()
    P = np.load(DATA / 'spa' / 'lap.npz')
    c, wl, wr = P['centre'], P['wl'], P['wr']
    out = dict(e=E, centre=c, wl=wl, wr=wr)
    for name, key in (('MNT_2021_2022', 't21'), ('MNT_2013_2014', 't13'), ('MNS_2021_2022', 's21')):
        g = grid_sampler(fr, name)
        out[key + 'L'] = surface.sample_beyond(g, c, wl, +1, E).astype(np.float32)
        out[key + 'R'] = surface.sample_beyond(g, c, wr, -1, E).astype(np.float32)
        print(name, 'done', flush=True)
    np.savez_compressed(DATA / 'spa' / 'sections.npz', **out)


if __name__ == '__main__':
    run()
