"""Read point samples in the national grids. Polygon and polyline fitting stays in survey metres."""
from functools import lru_cache
import numpy as np
import cv2
import rasterio
from rasterio.windows import Window
from sources import IMAGERY, SURVEY
from route import guide, left


@lru_cache(maxsize=10)
def tile(source, x, y):
    if source == 'dop':
        e, n = x//2000*2000, y//2000*2000
        jp2 = IMAGERY / source / f'dop20rgb_32_{e//1000}_{n//1000}_2_rp_2023.jp2'
        # Decode a quarter-km block once and cache it. The large JP2s have no alpha band.
        sub = SURVEY / 'dop' / f'{x}_{y}.npy'
        if sub.exists():
            return np.load(sub)
        with rasterio.open(jp2) as src:
            img = src.read([1, 2, 3], window=Window((x-e)*5, (n+2000-y-500)*5, 2500, 2500))
        rgb = np.ascontiguousarray(img.transpose(1, 2, 0))
        sub.parent.mkdir(parents=True, exist_ok=True)
        np.save(sub, rgb)
        return rgb
    png = IMAGERY / source / f'{x}_{y}.png'
    if not png.exists():
        raise FileNotFoundError(png)
    return cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)


def sample(source, xy, missing=False):
    """Sample in tile order, so a forest road only needs a few blocks resident at a time."""
    p = xy.reshape(-1, 2)
    cell = (p//500).astype(int)
    # Unique integer key in all three national grids.
    key = cell[:, 1]*65536+cell[:, 0]
    order = key.argsort(kind='stable')
    split = np.flatnonzero(np.diff(key[order])) + 1
    result = np.zeros((len(p), 3), np.uint8)
    for indices in np.split(order, split):
        x, y = cell[indices[0]]*500
        try:
            arr = tile(source, int(x), int(y))
        except (FileNotFoundError, rasterio.errors.RasterioIOError):
            if not missing:
                raise
            continue
        uv = ((p[indices]-[x, y+500])*[arr.shape[1]/500, -arr.shape[0]/500]-.5).astype(np.float32)
        for start in range(0, len(uv), 30000):
            sel = slice(start, start+30000)
            result[indices[sel]] = cv2.remap(arr, uv[sel,None], None, cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REPLICATE)[:,0]
    return result.reshape((*xy.shape[:-1], 3))


def strip(source, path, distances, missing=False):
    result = np.empty((len(path), len(distances), 3), np.uint8)
    normals = left(path)
    step = max(100, 1_000_000//len(distances))
    for start in range(0, len(path), step):
        block = slice(start, start+step)
        q = path[block,None,:] + normals[block,None,:]*distances[None,:,None]
        result[block] = sample(source, q, missing=missing)
    return result


if __name__ == '__main__':
    import sys
    name, source = sys.argv[1:3]
    g = guide(name)
    d = np.arange(-180, 181)*.1
    a = strip(source, g, d)
    SURVEY.mkdir(exist_ok=True, parents=True)
    np.savez(SURVEY / f'guide-{name}-{source}.npz', path=g, lateral=d, rgb=a)
    print(source, name, a.shape, np.percentile(a[:, 180], [1, 50, 99]))
