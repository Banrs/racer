"""Build the self-contained circuit assets. No images are shipped.

Regular deck rows are implicit. The remainder indexes those same outer
vertices. Signed fixed-point differences are byte-planed ahead of DEFLATE.
"""
import json
from pathlib import Path
import struct
import argparse
import zlib
import numpy as np

from mesh import Course, load
from ground_cover import world
from markings import segments
from turns import turns


class Writer:
    def __init__(self):
        self.blocks = []
        self.table = {}

    def emit(self,key,value,unit=1):
        q = np.asarray(value)
        if q.ndim==1:
            q = q[:,None]
        scaled = np.rint(q*unit).astype(np.int64)
        if not np.isfinite(q).all() or np.max(np.abs(scaled))>=2**31:
            raise ValueError(key)
        data = np.diff(scaled,axis=0,prepend=np.zeros((1,q.shape[1]),np.int64))
        self.blocks.append(data.T.astype('<i4',order='C').view('u1').reshape(q.shape[1],len(q),4).transpose(0,2,1).tobytes())
        self.table[key] = [len(q),q.shape[1],unit]

    def finish(self,header,field):
        payload = json.dumps(dict(header,arrays=self.table),separators=(',',':')).encode()
        raw = struct.pack('<I',len(payload))+payload+b''.join(self.blocks)+field.tobytes()
        return zlib.compress(raw,6,wbits=-15)


ASSETS = Path(__file__).resolve().parents[2] / 'src' / 'assets'


def pack(name, output=ASSETS):
    w = Writer()
    site = Course(name)
    t = site.t
    m = load(name,'mesh')
    cover = load(name,'cover')
    width = site.wall
    n = site.n
    header = dict(version=1,corners=turns(name,site),length=float(t['length']),origin=t['offset'].tolist(),
                  datum=int(t['datum']),pits={},runs=np.column_stack([width[k] for k in ('size','side','kind')]).tolist())
    if site.garage is not None:
        i,_,_,_,_,y,grade = site.garage
        header['garage'] = dict(run=i, level=float(y-t['datum']), grade=float(grade))
    w.emit('axis',t['xy']*[1,-1],10000)
    w.emit('left',t['normal']*[1,-1],1000000)
    w.emit('turn',t['k'],10000000)
    w.emit('width',t['edges'],1000)
    w.emit('span',m['span'],1000)
    w.emit('height',m['height']-t['datum'],2000)
    for label in ('','height','phase'):
        w.emit((label+'K') if label else 'kerb',np.column_stack([site.kerb[label+k] for k in 'LR']),1000)
    if 'bowl' in site.kerb:
        w.emit('bowl',site.kerb['bowl'],1000)
    w.emit('walls',world(site,width['xy']),1000)
    w.emit('wallBase',m['wallBase']-t['datum'],10000)
    w.emit('reach',np.column_stack([width['dL'],width['dR']]),100)
    for label,leg in site.legs.items():
        header['pits'][label] = len(leg['s'])
        w.emit(label, np.column_stack((world(site,leg['path']),leg['edges'],leg['s'])),1000)
    w.emit('marks',segments(site),10000)
    w.emit('tiles',cover['tiles'])
    # Keep nearby faces together. A cyclic permutation preserves winding.
    order = np.argsort(m['station'],kind='stable')
    remap = np.empty(len(order)+21*n,np.int32)
    remap[:21*n:21] = np.arange(n)
    remap[20:21*n:21] = np.arange(n)+n
    remap[order+21*n] = np.arange(len(order))+2*n
    tri = remap[m['faces']]
    tri = np.take_along_axis(tri,(np.argmin(tri,axis=1)[:,None]+[0,1,2])%3,1)
    a,b,c = tri[np.lexsort((tri[:,1],tri[:,0]))].T
    w.emit('tri',np.column_stack((a,b-a,c-a)))
    w.emit('apron',np.column_stack((world(site,m['extra']),m['high']-t['datum']))[order],1000)
    w.emit('where',np.column_stack((m['station'],m['lat'],m['shelf']))[order],100)
    payload = w.finish(header,cover['field'])
    output.mkdir(exist_ok=True, parents=True)
    dest = output / f'{name}_circuit.bin'
    partial = dest.with_suffix('.bin.part')
    partial.write_bytes(payload)
    partial.replace(dest)
    print(dest.name,round(len(payload)/1048576,3),'MiB',len(cover['tiles']),'pages',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ASSETS)
    parser.add_argument('names', nargs='+')
    args = parser.parse_args()
    for name in args.names:
        pack(name, args.out)
