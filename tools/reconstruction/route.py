"""Select the race route from public ways, used solely to locate the two lines to trace."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from sources import EPSG, GP, osm_features, projected

# Use an approximate place on the home straight for ordering. The zero is picked on the
# transverse painted stripe from the aerial survey after tracing.
ORIENT = dict(spa=(763440, 627040), sarthe=(491586, 6764740),
              nordschleife=(354171, 5578200), nurburgring24h=(353950, 5577955))
# Exclude all pit branches from the search. The cars take the chicanes before the pits.
PITS = {323851541, 257063576, 258179494, 354149765, 777192900, 777192901, 849478718}


def cycle(parts):
    pending = [list(p) for p in parts]
    path = pending.pop(0)
    while pending:
        linked = [p for p in pending if path[-1] in (p[0], p[-1])]
        if len(linked) != 1:
            raise ValueError(f'Route at {path[-1]} has {len(linked)} continuations')
        arm = linked[0]
        pending.remove(arm)
        if arm[0] != path[-1]:
            arm.reverse()
        path.extend(arm[1:])
    if path[0] != path[-1]:
        raise ValueError(f'Route from {path[0]} does not close')
    return path[:-1]


def trace_route(name):
    nodes, ways, ids = osm_features(name)
    parts = [ways[i] for i in ids if i not in PITS]
    if name == 'nurburgring24h':
        # At T13 we enter and exit by separate links. Split at their actual common OSM nodes,
        # and do the same at the T1 bypass and at the connections to the GP home straight.
        for w, a, b in [(41395670, 65385912, 65385942), (1149161210, 290934599, 290934250),
                        (1149161208, 290934238, 368405665)]:
            arm = ways[w]
            if arm in parts:
                parts.remove(arm)
            parts.extend((arm[:arm.index(a)+1], arm[arm.index(b):]))
        parts.extend(ways[i] for i in GP if i not in (1149161208, 1149161210))
    route = cycle(parts)
    xy = projected(name, [nodes[i] for i in route])
    # The four courses run clockwise on an east/north map.
    if np.sum(xy[:, 0] * (np.roll(xy[:, 1], -1) - np.roll(xy[:, 1], 1))) > 0:
        xy = xy[::-1]
    return xy


def length(xy):
    return np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)


def equidistant(xy, step=.5, n=None):
    station = np.r_[0, np.cumsum(length(xy))]
    if np.any(np.diff(station) < .001):
        raise ValueError('Zero length path segment')
    spline = CubicSpline(station, np.vstack((xy, xy[0])), bc_type='periodic', axis=0)
    count = n or round(station[-1]/step)
    return spline(np.arange(count)*station[-1]/count)


def unit(vec):
    return vec / np.linalg.norm(vec, axis=-1, keepdims=True).clip(1e-9)


def left(xy, radius=1):
    t = unit(np.roll(xy, -radius, 0)-np.roll(xy, radius, 0))
    return np.column_stack((-t[:, 1], t[:, 0]))


def guide(name):
    raw = equidistant(trace_route(name))
    smooth = gaussian_filter1d(raw, 7, axis=0, mode='wrap')
    path = equidistant(smooth)
    return np.roll(path, -np.argmin(np.linalg.norm(path-ORIENT[name], axis=1)), axis=0)


if __name__ == '__main__':
    for key in EPSG:
        g = guide(key)
        print(key, len(g), round(sum(length(g)), 2), g[0].round(2), left(g)[0].round(2))
