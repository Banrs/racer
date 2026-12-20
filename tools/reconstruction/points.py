"""Spatial blocks for working with the original drops and independent check points.

Eastings/northings are ALWAYS double precision outside a tile. Storing a whole
northing as a float32 would introduce half-metre steps in the German and French
surveys. No decimation of the laser returns is required.
"""
from functools import lru_cache
import sys
import numpy as np
from scipy.spatial import cKDTree
from sources import RAW, SURVEY, covering_tiles
from cloud import corridor, tiles, mask_for
from relief import CACHE as WALLONIA

SIZE = 125
LOCATION = SURVEY/'points'
COUNTRY = {'spa':'be', 'sarthe':'fr', 'nordschleife':'de', 'nurburgring24h':'de'}


def index(country):
    path = corridor(country)
    LOCATION.mkdir(exist_ok=True,parents=True)
    for key,origin,url in tiles(country):
        file = RAW / f'{key}.npz'
        flag = LOCATION / f'{key}.done'
        if not file.is_file():
            raise FileNotFoundError(f'Missing survey tile {file}. Run cloud.py {country} first.')
        if flag.exists() and flag.stat().st_mtime > file.stat().st_mtime:
            continue
        source = np.load(file)
        if np.any(source['origin'] != origin) or str(source['url']) != url:
            raise ValueError(f'Unexpected source for {key}')
        a = source['cloud']
        mask = mask_for(path,origin,reach=92)
        ok = mask[a[:,0].astype(int).clip(0,1000),a[:,1].astype(int).clip(0,1000)]
        a = a[ok]
        ids = np.minimum((a[:,:2]/SIZE).astype(np.int16),7)
        order = np.argsort(ids[:,0]*8+ids[:,1],kind='stable')
        sizes = np.bincount(ids[:,0]*8+ids[:,1],minlength=64)
        groups = np.split(order,np.cumsum(sizes)[:-1])
        for i,group in enumerate(groups):
            if not len(group):
                continue
            x,y = origin + np.array(divmod(i,8))*SIZE
            block = a[group]
            block[:,:2] -= [x-origin[0],y-origin[1]]
            np.save(LOCATION / f'{x}_{y}.npy',block)
        flag.write_text(f'{url}\n{len(a)}\n')
        print('indexed',key, len(a),flush=True)


def split(xy):
    """Deterministic holdout by position, including repeat returns at one coordinate."""
    i,j = np.rint(xy.T*100).astype(np.int64)
    return ((i*5717 ^ j*5801) % 11) == 0


@lru_cache(maxsize=16)
def load(country,x,y):
    if country=='be':
        samples = []
        for band in [0,1]:
            file = WALLONIA / f'{x}_{y}_{band}.npz'
            if not file.is_file():
                continue
            a = np.load(file)
            z = a['z']
            samples.append(np.column_stack((a['xy']-[x,y],z,np.full_like(z,2),np.zeros_like(z))))
        return np.vstack(samples) if samples else None
    f = LOCATION / f'{x}_{y}.npy'
    return np.load(f,mmap_mode='r') if f.is_file() else None


def blocks(name, path, reach, *, classes=None, subset='fit'):
    country = COUNTRY[name]
    size = 50 if country=='be' else SIZE
    if reach > size:
        keys = set()
        for m in np.linspace(0,reach,int(np.ceil(reach/size))+1)[1:]:
            keys.update(covering_tiles(path,size,m))
        keys = sorted(keys)
    else:
        keys = covering_tiles(path,size,reach+.1)
    for x,y in keys:
        b = load(country,x,y)
        if b is None:
            continue
        d2 = np.sum(np.maximum(np.abs(path-[x+size/2,y+size/2])-size/2,0)**2,axis=1)
        if d2.min()>(reach+1)**2:
            continue
        local = path[d2 < (reach+1)**2] - [x,y]
        low = local.min(0)-reach
        high = local.max(0)+reach
        ok = ((b[:,0]>=low[0]) & (b[:,0]<=high[0]) & (b[:,1]>=low[1]) & (b[:,1]<=high[1]))
        if classes is not None:
            ok &= np.isin(b[:,3],classes)
        points = b[ok].astype(float)
        points[:,:2] += [x,y]
        if subset!='all':
            points = points[split(points[:,:2]) == (subset=='check')]
        if len(points):
            yield points


def vicinity(name, path, reach, **opts):
    tree = cKDTree(path)
    for b in blocks(name,path,reach,**opts):
        d,i = tree.query(b[:,:2],distance_upper_bound=reach)
        ok = np.isfinite(d)
        if ok.any():
            yield b[ok], i[ok]


if __name__=='__main__':
    for country in sys.argv[1:]:
        index(country)
