"""Build the self-contained circuit assets. No images are shipped.

Regular deck rows are implicit. The remainder indexes those same outer
vertices. Signed fixed-point differences are zigzagged and byte-planed ahead of DEFLATE.
"""
import json
from pathlib import Path
import struct
import argparse
import zlib
from deflate import encode
import numpy as np

from mesh import Course, load
from ground_cover import world
from markings import segments
from turns import turns


def encode_cores(cores):
    """Group by the materials and edge distances already known in scan order.
    A cell normally continues the material on its left, or the one above
    at a vertical edge. The low nibble stores the material."""
    padded = np.pad(cores, ((0,0),(1,0),(1,1)), constant_values=240)
    left = padded[:,1:,:-2]
    corner, above, right = (padded[:,:-1,i:i+32] for i in range(3))
    group = sum((x<240).astype('u1') << (i+3) for i,x in enumerate((left,above,corner,right)))
    x,y,z = (v & 15 for v in (left,above,corner))
    group |= (x==y).astype('u1') | (x==z).astype('u1') << 1 | (y==z).astype('u1') << 2
    codes = cores ^ (np.where(x==z, y, x) | 240)
    key = group.ravel()
    sizes = np.bincount(key, minlength=128).astype('<u4')
    return sizes.tobytes() + codes.ravel()[np.argsort(key,kind='stable')].tobytes()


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
        # First predict along each cross-section. The column pass can then
        # store slope changes along the road, even when the grade is steep.
        source = np.diff(scaled,axis=1,prepend=0) if key=='height' else scaled
        codes = []
        for col in source.T:
            first = np.diff(col,prepend=0)
            options = []
            for order,d in enumerate((col,first,np.diff(first,prepend=0))):
                z = (d<<1)^(d>>63)
                if z.max()<2**32:
                    planes = (int(z.max()).bit_length()+7)//8
                    data = b''.join(((z>>(8*k))&255).astype(np.uint8).tobytes() for k in range(planes))
                    options.append((len(zlib.compress(data,9)),4*planes+order,data))
            if not options:
                raise ValueError(key)
            _,code,data = min(options,key=lambda o: o[0])
            codes.append(code)
            self.blocks.append(data)
        self.table[key] = [len(q),q.shape[1],unit,codes]
        return scaled

    def finish(self,header,field,tiles):
        # Each 34x34 cover page repeats two texels of its +x and +z neighbours: only the 32x32 cores are stored, then
        # the two +z rows of pages without a +z neighbour, then the two +x columns of pages without a +x neighbour.
        pages = np.asarray(field,np.uint8).reshape(-1,34,34)
        tiles = np.asarray(tiles).tolist()
        have = {tuple(t) for t in tiles}
        rows = [p[32:,:32] for (a,b),p in zip(tiles,pages) if (a,b+1) not in have]
        cols = [p[:,32:] for (a,b),p in zip(tiles,pages) if (a+1,b) not in have]
        payload = json.dumps(dict(header,arrays=self.table),separators=(',',':')).encode()
        cover = encode_cores(pages[:,:32,:32]) + b''.join(a.tobytes() for a in [*rows,*cols])
        raw = struct.pack('<I',len(payload))+payload+b''.join(self.blocks)+cover
        return encode(raw)


def face_codes(a,b,c,base,points):
    """Sorted fans. After a triangle (a,b,c), its far edge (b,c) predicts
    an oppositely wound neighbour starting at min(b,c). Keep the last
    such edge in each direction, just as unpack does."""
    if np.any((b<=a)|(c<=a)|(c==b)):
        raise ValueError('degenerate face')
    vertices = base+len(points)
    def opposite(x,y):
        last = np.full(vertices,-1,dtype=np.int32)
        i = np.flatnonzero(x>y)
        np.maximum.at(last,y[i],i)
        j = last[a]
        return np.where(x[j]==x,j,-1)
    eb,ec = opposite(b,c),opposite(c,b)
    prev = np.where(a==np.roll(a,1),np.roll(b,1),a)
    db = np.where(eb>=0,-1,b-prev)
    dc = np.where(ec>=0,0,c-a)
    # c can also be a b from another face in this fan. Odd looks
    # ahead, even looks back. Most references are one face away.
    for offset in (-3,3,-2,2,-1,1):
        other = (a==np.roll(a,-offset)) & (c==np.roll(b,-offset))
        dc[other] = -2*abs(offset)+int(offset>0)
    # Predict the fourth corner of a parallelogram across the last
    # matching edge. Otherwise use the start of the latest earlier fan,
    # or the preceding vertex for the start of a disconnected island.
    parent = np.full(vertices,-1,dtype=np.int32)
    np.maximum.at(parent,b,a)
    np.maximum.at(parent,c,a)
    p = parent[base+1:]-base
    p = np.where(p>=0,p,np.arange(len(p)))
    delta = points.copy()
    delta[1:] -= points[p]
    edge = np.where(b<c,eb,ec)
    valid = np.flatnonzero((edge>=0)&(a[edge]>=base))
    last = np.full(vertices,-1,dtype=np.int32)
    np.maximum.at(last,np.maximum(b,c)[valid],valid)
    k = np.flatnonzero(last>=0)
    j = edge[last[k]]
    delta[k-base] = points[k-base]+points[a[j]-base]-points[b[j]-base]-points[c[j]-base]
    return np.column_stack((a,db,dc)),delta


def lattice(site):
    """Approximate the conformal change of map projection by a local cubic.
    Eight samples determine its complex coefficients. Only the encoder
    needs a projection library. The correction keeps the original mm."""
    path = site.t['path']
    corner = np.floor(path.min(0))-150  # mesh.Extent
    step = np.array([1.2,2.07846096])
    center = corner + np.rint((path.mean(0)-corner)/step)*step
    phase = np.exp(2j*np.pi*np.arange(8)/8)
    circle = center+4096*np.column_stack((phase.real,phase.imag))
    x,z = world(site,circle).T
    coeff = [np.mean((x-1j*z)/((4096*phase)**k)) for k in range(4)]
    return center,[[q.real,q.imag] for q in coeff]


def apron_codes(grid,xy,mm,axis,left,width,where,length):
    """Reproduce restoreApron from quantized inputs, including the order
    of operations before rounding. The station is a projection onto one
    of the two road edges, in the plane of the original observations."""
    v = np.rint(xy[:,1]/1.03923048).astype(np.int64)
    u = np.rint(xy[:,0]/1.2-.5*v).astype(np.int64)
    x,y = 1.2*u+.6*v,1.03923048*v
    a,b = grid[3]
    for r,s in reversed(grid[:3]):
        a,b = a*x-b*y+r,a*y+b*x+s
    fix = mm[:,:2]-np.floor(np.column_stack((a,-b))*1000+.5)
    n = len(axis)
    ds = length/n
    segment = np.floor(where[:,0]/100/ds).astype(np.int64)
    i,j = segment%n,(segment+1)%n
    pos = mm[:,:2]/1000
    center,normal = axis/10000,left/1000000
    side = (((pos-center[i])*normal[i]).sum(axis=1)<0).astype(int)
    sign = 1-2*side
    def edge(k):
        w = width[k,side]/1000
        return w,center[k]+normal[k]*(sign*w)[:,None]
    wi,p = edge(i)
    wj,q = edge(j)
    d,e = q-p,pos-p
    t = ((d*e).sum(axis=1)/(d*d).sum(axis=1)).clip(0,1)
    gap = e-d*t[:,None]
    scale2 = grid[1][0]**2+grid[1][1]**2
    lat = wi+(wj-wi)*t+np.sqrt((gap*gap).sum(axis=1)/scale2)
    station = np.floor(100*((segment+t)*ds)+.5)
    err = np.column_stack((fix,where[:,0]-station))
    if not np.isfinite(err).all() or np.max(np.abs(err))>=32768:
        raise ValueError('apron correction')
    offsets = np.column_stack((segment,where[:,1]-np.floor(sign*100*lat+.5),where[:,2]))
    return np.column_stack((u,v,mm[:,2])),offsets,err


def station_codes(axis, left, turn, step):
    """Predict the cross-section normal from the bend across two stations.
    Use the same fourth-order rotation in both languages. The average
    tangent over a station then predicts its displacement in tenths of mm."""
    x, y = left[:-2].T
    a = turn[1:-1] * (-2*step/1e7)
    aa = a*a
    s, c = a*(1-aa/6), 1-aa*(.5-aa/24)
    delta = left.copy()
    delta[2:] -= np.floor(np.column_stack((c*x-s*y, s*x+c*y))+.5).astype(np.int64)
    x, y = (left[:-1]+left[1:]).T
    move = axis.copy()
    move[1:] -= axis[:-1] + np.floor(np.column_stack((-y,x))*(step/200)+.5).astype(np.int64)
    return move, delta


def stroke_codes(marks):
    """X zero denotes a reference to any matching end. Offset positive
    coordinates and zero so the origin remains a valid literal."""
    ends = {tuple(p): j for j,p in enumerate(marks[:,2:4])}
    out = marks.copy()
    for i,p in enumerate(marks[:,:2]):
        j = ends.get(tuple(p))
        if j is not None:
            out[i,:2] = 0, j-i
        elif p[0] >= 0:
            out[i,0] += 1
    return out


ASSETS = Path(__file__).resolve().parents[2] / 'src' / 'assets'


def pack(name, output=ASSETS):
    w = Writer()
    site = Course(name)
    t = site.t
    m = load(name,'mesh')
    cover = load(name,'cover')
    width = site.wall
    n = site.n
    header = dict(version=7,corners=turns(name,site),length=float(t['length']),origin=t['offset'].tolist(),
                  datum=int(t['datum']),pits={},runs=np.column_stack([width[k] for k in ('size','side','kind')]).tolist())
    if site.garage is not None:
        i,_,_,_,_,y,grade = site.garage
        header['garage'] = dict(run=i, level=float(y-t['datum']), grade=float(grade))
    axis = np.rint(t['xy']*[10000,-10000]).astype(np.int64)
    left = np.rint(t['normal']*[1000000,-1000000]).astype(np.int64)
    turn = w.emit('turn',t['k'],10000000)[:,0]
    move, delta = station_codes(axis,left,turn,header['length']/n)
    w.emit('axis',move/10000,10000)
    w.emit('left',delta/1000000,1000000)
    widths = w.emit('width',t['edges'],1000)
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
    marks = np.rint(segments(site)*10000).astype(np.int64)
    w.emit('marks',stroke_codes(marks)/10000,10000)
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
    center,header['grid'] = lattice(site)
    xy = m['extra'][order]
    where = np.rint(np.column_stack((m['station'],m['lat'],m['shelf']))[order]*100).astype(np.int64)
    mm = np.rint(np.column_stack((world(site,xy),m['high'][order]-t['datum']))*1000).astype(np.int64)
    points,offsets,fix = apron_codes(header['grid'],xy-center,mm,axis,left,widths,where,header['length'])
    faces,delta = face_codes(a,b,c,2*n,points)
    w.emit('tri',faces)
    w.emit('where',offsets/100,100)
    w.emit('apron',delta/1000,1000)
    w.emit('fix',fix)
    payload = w.finish(header,cover['field'],cover['tiles'])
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
