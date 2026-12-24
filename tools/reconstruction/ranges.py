"""Selective COPC reader for IGN. Fetch only the octree leaves intersecting the
corridor plus their parents, at full return density. Keep completed reads for retries.
"""
from concurrent.futures import ThreadPoolExecutor
import time

import laspy
import numpy as np
import requests
from laspy.copc import load_octree_for_query

from cloud import RAW, tiles, mask_for, corridor


class Source:
    def __init__(self, key, url):
        self.directory = RAW / 'copc' / key
        self.directory.mkdir(parents=True, exist_ok=True)
        self.url = url
        self.pos = 0

    def block(self, start, size):
        file = self.directory / f'{start}_{size}'
        if file.is_file() and file.stat().st_size == size:
            return file.read_bytes()
        stop = start+size-1
        for k in range(4):
            try:
                r = requests.get(self.url, headers={'Range': f'bytes={start}-{stop}'}, timeout=90)
                r.raise_for_status()
                if r.status_code != 206 or not r.headers.get('content-range','').startswith(f'bytes {start}-{stop}/') or len(r.content) != size:
                    raise ValueError(f'Incomplete range at {start}')
                file.write_bytes(r.content)
                return r.content
            except (requests.RequestException,ValueError):
                if k==3:
                    raise
                time.sleep(4+k*6)

    def seek(self, pos, whence=0):
        assert whence==0
        self.pos = pos

    def tell(self):
        return self.pos

    def read(self, n):
        if not n:
            return b''
        start = self.pos
        self.pos += n
        if start+n <= 16384:
            return self.block(0,16384)[start:start+n]
        return self.block(start,n)

    def close(self):
        pass


def collect(key, origin, url, xyz, pool):
    src = Source(key, url)
    reader = laspy.CopcReader(src)
    mask = mask_for(xyz,origin)
    nodes = load_octree_for_query(src, reader.copc_info, reader.root_page)
    def relevant(node):
        x,y = np.floor(node.bounds.mins[:2]-origin).astype(int).clip(0,1000)
        u,v = np.ceil(node.bounds.maxs[:2]-origin).astype(int).clip(0,1000)
        return node.point_count > 0 and mask[x:u+1,y:v+1].any()
    chosen = sorted([node for node in nodes if relevant(node)],key=lambda n:n.offset)
    groups = []
    for node in chosen:
        if not groups or node.offset != groups[-1][0]+groups[-1][1]:
            groups.append([node.offset,0])
        groups[-1][1] += node.byte_size
    print(key, len(chosen), 'of',len(nodes),'nodes',len(groups),'reads, MB',round(sum(g[1] for g in groups)/1e6),flush=True)
    for res in pool.map(lambda pair:len(src.block(*pair)),groups):
        pass
    # laspy uses the exact contiguous byte ranges pre-fetched above.
    cloud = reader._fetch_and_decompress_points_of_nodes(chosen)
    x,y = np.asarray(cloud.x)-origin[0],np.asarray(cloud.y)-origin[1]
    ok = mask[x.astype(int).clip(0,1000),y.astype(int).clip(0,1000)]
    pts = cloud[ok]
    data = np.column_stack((x[ok],y[ok],pts.z,pts.classification,pts.intensity)).astype('f')
    part = RAW / f'cropped-{key}.npz'
    np.savez_compressed(part, cloud=data, origin=origin, url=url)
    part.replace(RAW/f'{key}.npz')
    print(key,'saved',len(data),flush=True)


if __name__ == '__main__':
    import sys
    selected = sys.argv[1:]
    road = corridor('fr')
    order = ['491_6764','491_6765','492_6765','492_6766','493_6765','493_6764','493_6763',
             '493_6762','491_6763','491_6762','492_6761','492_6762','493_6760','493_6761']
    def rank(row):
        return order.index(row[0]) if row[0] in order else len(order)
    with ThreadPoolExecutor(max_workers=2 if selected else 4) as workers:
        for key, origin, url in sorted(tiles('fr'),key=rank):
            if (RAW/f'{key}.npz').exists() or (selected and key not in selected):
                continue
            collect(key,origin,url,road,workers)
