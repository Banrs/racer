"""Independent barrier runs in the ground plane.

The clearance transects only locate candidate faces. Ends, returns, the
inside of a hairpin and the two sides of a pit wall have their own paths.
The final test uses the same segments for scenery and for collisions.
"""
from dataclasses import dataclass
import sys
import numpy as np
import shapely as sh
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from sources import SURVEY
from alignment import speed
from pitheight import measured
from route import unit
from barrier_fit import runs

# Shared with BARRIER in track.js. A face lies on the surveyed line. The
# supporting structure extends outwards from it, away from the road.
RAIL,CONCRETE,FENCE,TYRES,PITS = range(5)


def interpolate(data,s):
    i = np.floor(s).astype(int)
    f = s-i
    if data.ndim>1:
        f = f[:,None]
    return data[i%len(data)]*(1-f)+data[(i+1)%len(data)]*f


def coordinates(pairs):
    if isinstance(pairs,str):
        return np.asarray([tuple(map(float,q.split(','))) for q in pairs.split()])
    return np.asarray(pairs,float)


def distribute(xy, spacing=2., smooth=0.):
    # Parameterise by the wall's arc length before smoothing; a single
    # control interval can span a greater distance on an outside radius.
    a = np.r_[0,np.cumsum(speed(np.diff(xy,axis=0)))]
    if np.min(np.diff(a))<.001:
        raise ValueError('coincident wall anchors')
    curve = CubicSpline(a,xy,bc_type='natural')
    u = np.linspace(0,a[-1],max(3,round(a[-1]*3)+1))
    points = curve(u)
    if smooth:
        # Continue with reflected differences to hold the end positions.
        k = min(len(points)-1,round(12*smooth))
        buf = np.vstack((2*points[0]-points[k:0:-1],points,2*points[-1]-points[-2:-2-k:-1]))
        points = gaussian_filter1d(buf,3*smooth,axis=0)[k:-k]
    step = speed(np.diff(points,axis=0))
    s = np.r_[0,np.cumsum(step)]
    # Bound the chord error around the small radius of a pit exit.
    tangent = unit(np.diff(points,axis=0))
    angle = np.r_[0,speed(np.diff(tangent,axis=0))]
    budget = np.r_[0,np.cumsum(np.maximum(step/spacing,np.minimum(angle/.062,step/.7)))]
    station = np.interp(np.linspace(0,budget[-1],int(np.ceil(budget[-1]))+1),budget,s)
    return np.stack([np.interp(station,s,column) for column in points.T],axis=1)


@dataclass
class Run:
    tag: str
    side: str
    kind: int
    xy: np.ndarray


class Site:
    def __init__(self,name):
        self.name = name
        self.t = dict(np.load(SURVEY/f'{name}-stations.npz'))
        self.n = len(self.t['path'])
        self.w = dict(np.load(SURVEY/f'{name}-barriers.npz'))
        self.kerb = dict(np.load(SURVEY/f'{name}-kerbs.npz'))
        self.pits = measured(name)
        self.lines = []

    def add(self,side,kind,p,smooth=0.,tag=''):
        if len(p)<2:
            return
        q = distribute(p,3.2 if kind==RAIL else 2.4,smooth)
        self.lines.append(Run(tag or f'{self.name}-{side}{len(self.lines)}',side,kind,q))

    def xy(self,side,kind,frame,data,tag=''):
        p = np.asarray(frame(*[(x,y,0,0) for x,y in coordinates(data)]))[:,:2]
        # A long tangent must not bow in response to a short turn at a
        # garage or gate. Support its bearing up to each end of the curve.
        spans = speed(np.diff(p,axis=0))
        pts = [p[0]]
        for i,length in enumerate(spans):
            if length>33:
                u = np.linspace(5,length-5,2+int(length/15))[:,None]/length
                pts.extend(p[i]+u*(p[i+1]-p[i]))
            pts.append(p[i+1])
        self.add(side,kind,np.asarray(pts),tag=tag)

    def edge(self,side,s,d):
        sg = 1 if side=='L' else -1
        return interpolate(self.t[side],s)+interpolate(self.t['N'],s)*(sg*d[:,None])

    def offset(self,side,kind,data,tag='',snap=0.):
        # Distances are measured beyond the painted edge. PCHIP has no
        # overshoot as the wall transitions from one setback to another.
        u,d = coordinates(data).T
        s = np.linspace(u[0],u[-1],round(u[-1]-u[0])+1)
        profile = PchipInterpolator(u,d)(s)
        if snap:
            k = np.rint(s).astype(int)%self.n
            err = self.w[side][k]-profile
            weight = np.clip((self.w['q'+side][k]-.12)*4,0.,1.)/(1+(err/snap)**4)
            adjust = gaussian_filter1d(weight*err,4.)/(.18+gaussian_filter1d(weight,4.))
            profile += adjust*(((s-u[0])*(u[-1]-s))/max(1,s[-1]-s[0])/8).clip(0,1)
        points = self.edge(side,s,profile)
        self.add(side,kind,points,1.65,tag or f'{side}{u[0]:g}-{u[-1]:g}')

    def pit(self,tag,side,kind,data,label=''):
        leg = self.pits[tag]
        u,d = coordinates(data).T
        s = np.linspace(u[0],u[-1],round(u[-1]-u[0])+1)
        if s[0]<0 or s[-1]>len(leg['path'])-1:
            raise ValueError(f'{tag} {s[0]}..{s[-1]} exceeds pit through lane')
        sg = 1 if side=='L' else -1
        q = interpolate(leg['path'],s)+interpolate(leg['N'],s)*(sg*PchipInterpolator(u,d)(s)[:,None])
        self.add(side,kind,q,1.36,label or f'{tag}-{side}{u[0]:g}')

    def connect(self,index=-1):
        # Stitch adjoining runs when a change of construction has no gate.
        x,y = self.lines[index-1],self.lines[index]
        separation = np.linalg.norm(x.xy[-1]-y.xy[0])
        if separation>8:
            raise ValueError(f'{x.tag} to {y.tag}: seam of {separation:.2f} m')
        x.xy[-1] = y.xy[0] = .5*(x.xy[-1]+y.xy[0])

    def series(self,side,*entries):
        for kind,data in entries:
            self.offset(side,kind,data,snap=.6)
            if len(self.lines)>1 and np.linalg.norm(self.lines[-1].xy[0]-self.lines[-2].xy[-1])<.5:
                self.connect()


def build(name):
    s = Site(name)
    if name=='spa':
        from spa_walls import layout
    elif name=='sarthe':
        from sarthe_walls import layout
    else:
        from ring_walls import layout
    layout(s)
    return s


def back_edge(xy,side,kind):
    d = np.gradient(xy,axis=0)
    normal = unit(np.column_stack((-d[:,1],d[:,0])))
    return xy+normal*([.24,.60,.60,.92,.60][kind]*(1 if side=='L' else -1))


def collisions(site,debug=False):
    t = site.t
    race = sh.Polygon(t['L'],[t['R']])
    sh.prepare(race)
    paths = {key:sh.LineString(leg['path']) for key,leg in site.pits.items()}
    failures = []
    reach = {k:(100,None,-1) for k in paths}
    fronts = []
    for j,b in enumerate(site.lines):
        back = back_edge(b.xy,b.side,b.kind)
        boundary = sh.LineString(b.xy)
        body = sh.Polygon(np.vstack((b.xy,back[::-1])))
        fronts.append(boundary)
        if not boundary.is_simple or not body.is_valid:
            failures.append((b.tag,'fold',sh.is_valid_reason(body)))
        if race.intersects(body):
            x=sh.get_coordinates(sh.intersection(race,sh.make_valid(body)))
            failures.append((b.tag,'pavement',cKDTree(t['path']).query(x)[1][[0,-1]]))
        for tag,v in paths.items():
            dist = body.distance(v)
            if dist<reach[tag][0]:
                leg = site.pits[tag]
                hit = sh.get_coordinates(sh.shortest_line(v,body))[0]
                i = cKDTree(leg['path']).query(hit)[1]
                reach[tag] = (round(dist,3),b.tag,int(i))
            if dist<1.3:
                fails = np.flatnonzero(sh.distance(body,sh.points(site.pits[tag]['path']))<1.30)
                failures.append((b.tag,tag,round(dist,3),runs_from_ids(fails)))
    tree = sh.STRtree(fronts)
    a,b = tree.query(fronts,predicate='crosses')
    for j,k in zip(a[a<b],b[a<b]):
        failures.append((site.lines[j].tag,site.lines[k].tag,'cross'))
    print(site.name,len(site.lines),'runs','minimum pit clearance',reach,flush=True)
    if failures and not debug:
        raise ValueError(f'{site.name}: invalid barrier(s) {failures[:12]}')
    for item in failures[:30]:
        print(*item)
    return failures


def runs_from_ids(x):
    return [(int(j[0]),int(j[-1])) for j in np.split(x,np.flatnonzero(np.diff(x)>1)+1) if len(j)]


def measure_envelope(site,curves):
    # Intersect all faces with normals only AFTER the actual wall network
    # has been built. This secondary measurement is for setback of distant
    # scenery, never for collision. It may be discontinuous at marshal gates.
    t = site.t
    a = np.vstack([p[:-1] for p in curves])
    b = np.vstack([p[1:] for p in curves])
    walls = sh.linestrings(np.stack([a,b],axis=1))
    tree = sh.STRtree(walls)
    ends = np.vstack([p[[0,-1]] for p in curves])
    endpoints = sh.STRtree(sh.points(ends))
    def cross(a,b):
        return a[:,0]*b[:,1]-a[:,1]*b[:,0]
    result = {}
    for k,sign in zip('LR',[1,-1]):
        start,dir = t[k],t['N']*sign
        length = 98.
        ray = sh.linestrings(np.stack([start,start+dir*length],axis=1))
        i,j = tree.query(ray,predicate='intersects')
        d = cross(a[j]-start[i],b[j]-a[j])/cross(dir[i],b[j]-a[j])
        first = np.full(len(start),np.inf)
        np.minimum.at(first,i,d)
        # Closed segment ends belong to the wall. A station normal
        # constructed in projected coordinates can miss its own end
        # by a nanometre after rounding at northings of 5,500 km.
        # Only include coincident endpoints, never bridge an opening.
        i,j = endpoints.query(ray,predicate='dwithin',distance=1e-6)
        d = ((ends[j]-start[i])*dir[i]).sum(1)
        np.minimum.at(first,i,d.clip(0,length))
        valid = np.isfinite(first)
        missed = runs(~valid)
        print(k,'face coverage',round(valid.mean(),4),'missing',[(a,b) for a,b in missed if b-a>=9][:18],flush=True)
        idx = np.arange(len(first))
        first[~valid] = np.interp(idx[~valid],idx[valid],first[valid],period=len(first))
        result['d'+k] = first
        result['gap'+k] = ~valid
    return result


def export(site):
    runs = site.lines
    vectors = {
        'xy':np.vstack([r.xy for r in runs]),
        'side':np.array([int(r.side=='R') for r in runs]),
        'kind':np.array([r.kind for r in runs]),
        'size':np.array([len(r.xy) for r in runs]),
        'tag':np.array([r.tag for r in runs]),
    }
    vectors.update(measure_envelope(site,[r.xy for r in runs]))
    np.savez(SURVEY/f'{site.name}-walls.npz',**vectors)


if __name__=='__main__':
    for name in sys.argv[1:]:
        b=build(name)
        if not collisions(b,True):
            export(b)
        else:
            raise ValueError(f'{name}: barrier conflict')
