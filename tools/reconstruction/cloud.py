"""Crop the original LVermGeoRP & IGN point observations without gridding, ground
filtering or smoothing. Coordinates relative to the tile corner preserve millimetres.
"""
import argparse
import json

import laspy
import numpy as np
from scipy.ndimage import distance_transform_edt

from route import guide
from sources import RAW, RLP, IGN, covering_tiles, download

# The unused GP loop and its paved apron remain visible around the
# short 24 h link, beyond the usual swath on the outside of turn two.
ARENA = (353180, 5577440, 353580, 5577870)


def corridor(country):
    if country == 'fr':
        return guide('sarthe')
    return np.vstack([guide('nordschleife'), guide('nurburgring24h')])


def tiles(country):
    xy = corridor(country)
    urls = {}
    if country == 'fr':
        west, south = np.floor(xy.min(0)-150).astype(int)
        east, north = np.ceil(xy.max(0)+150).astype(int)
        q = dict(SERVICE='WFS', VERSION='2.0.0', REQUEST='GetFeature',
                 TYPENAMES='IGNF_LIDAR-HD_METADONNEE:metadata', outputFormat='application/json',
                 srsName='EPSG:2154', bbox=f'{west},{south},{east},{north},EPSG:2154')
        index = RAW / 'lidar_fr.json'
        download(index, IGN + '/wfs/ows', q, fmt=b'{')
        for f in json.loads(index.read_bytes())['features']:
            origin = tuple(np.rint(np.min(f['geometry']['coordinates'][0][0],axis=0)).astype(int))
            url = f['properties']['url_npl']
            if not url.startswith(IGN+'/telechargement/download/LiDARHD-NUALID/') or not url.endswith('.laz'):
                raise ValueError(f'Unrecognised tile URL {url}')
            urls[origin] = url
    for x, y in covering_tiles(xy, 1000, 102):
        box = np.array([x, y])
        if np.linalg.norm(np.maximum(0, np.abs(xy-box-500)-500), axis=1).min() > 95:
            continue
        key = f'{x//1000}_{y//1000}'
        url = urls[x,y] if country == 'fr' else f'{RLP}/las/current/las/lpolpg_32_{key}_1_rp.laz'
        yield key, box, url


def mask_for(xy, origin, reach=98):
    buf = reach + 4
    grid = np.ones((1001+2*buf,)*2, np.uint8)
    ij = (xy-origin+buf).astype(int)
    ii = ij[((ij>=0) & (ij<len(grid))).all(axis=1)]
    grid[tuple(ii.T)] = 0
    mask = distance_transform_edt(grid)[buf:-buf, buf:-buf] <= reach
    x,y = origin
    a,b,c,d = ARENA
    if x <= a < c < x+1000 and y <= b < d < y+1000:
        mask[a-x:c-x,b-y:d-y] = True
    return mask


def read_points(file, url, mask, origin):
    with laspy.open(file, laz_backend=laspy.LazBackend.Lazrs) as fh:
        for cloud in fh.chunk_iterator(500_000):
            x, y = np.asarray(cloud.x) - origin[0], np.asarray(cloud.y) - origin[1]
            ok = mask[x.astype(int).clip(0,1000), y.astype(int).clip(0,1000)]
            if ok.any():
                pts = cloud[ok]
                value = pts.Reflectance if url.startswith(RLP) else pts.intensity
                yield np.column_stack((x[ok], y[ok], pts.z, pts.classification, value)).astype('f')


def fetch(country):
    xy = corridor(country)
    for key, origin, url in reversed(list(tiles(country))):
        cache = RAW / (key+'.npz')
        if cache.exists():
            continue
        file = RAW / ('survey-'+key+'.laz')
        download(file, url, fmt=b'LASF', delay=1)
        mask = mask_for(xy, origin)
        points = np.vstack(list(read_points(file, url, mask, origin)))
        partial = RAW / ('writing-'+key+'.npz')
        np.savez_compressed(partial, cloud=points, origin=origin, url=url)
        partial.replace(cache)
        print(key, len(points), flush=True)
        file.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('country', choices=['de', 'fr'])
    fetch(parser.parse_args().country)
