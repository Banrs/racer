"""SPW's native 50 cm ground cells inside the Spa survey corridor (Lambert 2008)."""
import json
import time
import numpy as np
import requests
from scipy.ndimage import distance_transform_edt
from sources import WALLONIE, RAW
from route import guide

API = WALLONIE + '/rest/services/RELIEF/WALLONIE_MNT_2021_2022/MapServer/identify'
CACHE = RAW / 'spw'


def request(xy,api=API):
    bbox = np.r_[xy.min(axis=0)-1, xy.max(axis=0)+1]
    data = dict(geometry=json.dumps({'points': xy.tolist(), 'spatialReference': {'wkid': 3812}},
                                    separators=(',', ':')), geometryType='esriGeometryMultipoint', sr=3812,
                layers='all', tolerance=0, mapExtent=','.join(map(str, bbox)),
                imageDisplay='2000,2000,96', returnGeometry='true', f='json')
    for attempt in range(4):
        try:
            r = requests.post(api, data=data, timeout=80)
            r.raise_for_status()
            rows = r.json()['results']
            points = np.array([[row['geometry']['x'], row['geometry']['y']] for row in rows])
            if points.shape != xy.shape or np.max(np.abs(points-xy)) > .01:
                raise ValueError(f'SPW grid mismatch {len(points)} / {len(xy)}')
            values = [next(v for k, v in row['attributes'].items() if k.endswith('Pixel Value')) for row in rows]
            z = np.array([float(str(v).replace(',', '.')) for v in values], np.float32)
            if np.any((z < 200) | (z > 650)):
                raise ValueError('SPW cell outside plausible relief')
            return z
        except (requests.RequestException, ValueError, KeyError) as e:
            print('SPW retry', attempt, e, flush=True)
            if attempt >= 2 and len(xy) > 512:
                return np.concatenate([request(block,api) for block in np.array_split(xy, 2)])
            time.sleep(2+attempt*5)
    raise RuntimeError('SPW elevation request failed')


def ground_tile_centres():
    path = guide('spa')
    low = (path.min(0)//100)*100-100
    high = (path.max(0)//100)*100+200
    field = np.ones((high-low).astype(int), np.uint8)
    field[tuple((path-low).astype(int).T)] = 0
    distance = distance_transform_edt(field)
    for band in (0, 1):
        for x in range(0, len(field), 50):
            for y in range(0, field.shape[1], 50):
                dist = distance[x:x+50, y:y+50]
                if dist.min() > (14 if band == 0 else 92):
                    continue
                # Retain every cell within 14 m, 1 m beyond to 25 m and 2 m to the outer survey boundary.
                origin = (low+[x, y]).astype(int)
                if band:
                    pos = np.column_stack(np.where((dist > 14) & (dist <= 92)))
                    pos = pos[(dist[tuple(pos.T)] <= 25) | ((pos % 2 == 0).all(axis=1))]
                    pts = pos + origin + .25
                else:
                    pos = np.column_stack(np.where(dist <= 14))
                    pts = (pos[:, None, :] + np.array([[.25,.25],[.25,.75],[.75,.25],[.75,.75]])).reshape(-1, 2) + origin
                if len(pts):
                    yield band, origin, pts


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for band, origin, pts in ground_tile_centres():
        dest = CACHE / f'{origin[0]}_{origin[1]}_{band}.npz'
        if dest.is_file():
            continue
        z = np.concatenate([request(block) for block in np.array_split(pts, int(np.ceil(len(pts)/4250)))])
        np.savez_compressed(dest, xy=pts, z=z)
        print(dest.name, len(pts), round(float(np.median(z)), 2), flush=True)


def canopy():
    """One-metre digital surface model, to distinguish barriers and canopy
    from ground returns. Keep the ground measurement separate."""
    path = guide('spa')
    from sources import covering_tiles
    from scipy.spatial import cKDTree
    tree = cKDTree(path)
    location = RAW/'mns'
    location.mkdir(parents=True,exist_ok=True)
    for x,y in covering_tiles(path,100,92):
        target = location/f'{x}_{y}.npz'
        if target.exists():
            continue
        ij = np.indices((100,100)).reshape(2,-1).T
        pts = ij+[x+.5,y+.5]
        d = tree.query(pts,distance_upper_bound=92)[0]
        xy = pts[(d>4)&(d<92)]
        if not len(xy):
            continue
        batches = np.array_split(xy,int(np.ceil(len(xy)/4250)))
        z = np.concatenate([request(batch,API.replace('_MNT_','_MNS_')) for batch in batches])
        np.savez_compressed(target,xy=xy,z=z)
        print(target.name,len(z),np.percentile(z,[0,50,100]).round(2),flush=True)


if __name__ == '__main__':
    import sys
    if 'mns' in sys.argv:
        canopy()
    else:
        fetch()
