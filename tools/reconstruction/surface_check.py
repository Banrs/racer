"""Cast vertical rays at the assembled triangles.

The same simple barycentric test is used for the road, pit entries and
irregular apron. It does not call the fitting code or interpolate a height
profile. Report held-out returns including disagreements within the broad
road-height envelope. A gross-error count is useful with moving traffic.
"""
import sys
import numpy as np
from scipy.spatial import cKDTree
from mesh import Course, load, COLUMNS, core_faces, signed_area, boundary


class Cast:
    def __init__(self,site):
        self.site = site
        m = self.mesh = load(site.name,'mesh')
        self.p = np.vstack((m['deck'].reshape(-1,2),m['extra']))
        self.h = np.r_[m['height'].ravel(),m['high']]
        self.f = np.vstack((core_faces(site.n),m['faces']))
        area = signed_area(self.p,self.f)
        if not (np.all(np.isfinite(self.h)) and np.all(area>.0005)):
            raise ValueError(f'invalid geometry at {area.argmin()}')
        # Any open edge not on the explicit terrain cut is a hole.
        def codes(p):
            return np.sort(p[:,0].astype('i8')*len(self.h)+p[:,1])
        if not np.array_equal(codes(boundary(self.f)),codes(m['outer'])):
            raise ValueError('ground has extra boundary loops')
        center = (self.p[self.f[:,0]]+self.p[self.f[:,1]]+self.p[self.f[:,2]])/3.
        self.tree = cKDTree(center)

    def closest(self,p):
        y = np.full(len(p),np.nan)
        face = np.full(len(p),-1,dtype=int)
        for k in [5,20,128]:
            idx = np.flatnonzero(face<0)
            if not len(idx):
                break
            q = p[idx]
            i = self.tree.query(q,k)[1]
            a,b,c = (self.p[self.f[i,j]] for j in range(3))
            def cross(u,v):
                return u[:,:,0]*v[:,:,1]-v[:,:,0]*u[:,:,1]
            A = cross(b-a,c-a)
            v,w = cross(q[:,None]-a,c-a)/A,cross(b-a,q[:,None]-a)/A
            inside = (v>=-2e-7)&(w>=-2e-7)&(v+w<=1.0000002)
            ok = np.flatnonzero(inside.any(1))
            take = ok,inside[ok].argmax(1)
            dest = idx[ok]
            face[dest] = i[take]
            hs = self.h[self.f[face[dest]]]
            y[dest] = hs[:,0]+(hs[:,1]-hs[:,0])*v[take]+(hs[:,2]-hs[:,0])*w[take]
        if (face<0).any():
            raise ValueError(f'missed {sum(face<0)} samples, first at {p[face<0][0]}')
        return y,face

    def cast(self,p):
        return (np.hstack(part) for part in zip(*(self.closest(q)
                for q in np.array_split(p,1+len(p)//32000))))

    def pit(self,key,leg):
        u,d,t,z = leg['check'].T
        p = xy(leg,u,d)
        y,face = self.cast(p)
        err = errors(key,y-z,u)
        # Probe the entire path, including the last metre of a merge.
        # A 2.1 m car must fit across the lane without a step at a join.
        q = leg['path'][:,None]+leg['N'][:,None]*np.linspace(-1.05,1.05,7)[None,:,None]
        h,f = self.cast(q.reshape(-1,2))
        h = h.reshape(len(q),-1)
        cross = abs(np.diff(h,axis=1)).max(1)/.35
        grade = abs(np.diff(h,axis=0)).max(1)
        answer = abs(h[:,3]-leg['through'])
        print(f'  fast lane crossfall {cross.max():.3f}@{cross.argmax()} '
              f'grade {grade.max():.3f}@{grade.argmax()} '
              f'max through deviation {answer.max():.3f}@{answer.argmax()}')
        if err[1]>7 or cross.max()>.16 or grade.max()>.20 or answer.max()>.06:
            raise ValueError(f'{key}: check the lane, joins and surrounding foundations')

    def road(self):
        c = load(self.site.name,'check')
        s,t = c['station'],c['across']
        p = xy(self.site.t,s,None,t)
        y,face = self.cast(p)
        return errors('race',y-c['z'],s)


def xy(leg,s,d,t=None):
    i = s.astype(int)
    f = (s-i)[:,None]
    j = (i+1)%len(leg['path'])
    def at(key):return leg[key][i]+(leg[key][j]-leg[key][i])*f
    if d is None:
        width = at('edges')
        d = t*width.sum(1)-width[:,1]
    normal = at('N')
    return at('path')+normal*(d/np.linalg.norm(normal,axis=1))[:,None]


def errors(tag,e,u):
    n = len(e)
    mean = np.bincount(u.astype(int),weights=e)/np.maximum(1,np.bincount(u.astype(int)))
    peak = np.argmax(abs(mean))
    q = np.percentile(abs(e)*100,[50,95,99])
    print(f'  {tag} {n} held out |error| cm (median, p95, p99) {q.round(2)} '
          f'over 40 cm {sum(abs(e)>.4)} max 1m mean {mean[peak]:+.3f} m @{peak}',flush=True)
    return q


def validate(name):
    site = Course(name)
    model = Cast(site)
    print(name,len(model.h),'vertices',len(model.f),'triangles',flush=True)
    err = model.road()
    for key,leg in site.legs.items():
        model.pit(key,leg)
    # Wall feet must be inside the same terrain cover, not supported by
    # the raster of the far mountains visible behind them.
    y,f = model.cast(site.wall['xy'])
    shelf = np.r_[np.zeros(COLUMNS*site.n),model.mesh['shelf']]
    left = (shelf[model.f[f]]>0).any(1)
    print('  wall samples on skirt',left.sum(),flush=True)
    if left.any():
        raise ValueError('wall rests on the skirt')
    if err[1]>7:
        raise ValueError('p95 discrepancy over 7 cm')


if __name__ == '__main__':
    for name in sys.argv[1:]:
        validate(name)
