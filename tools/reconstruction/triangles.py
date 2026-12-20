"""Vertical intersections with a triangular height field in survey coordinates."""
import numpy as np
from scipy.spatial import cKDTree


class TriangleField:
    def __init__(self,points,heights,faces):
        self.p,self.h,self.f = points,heights,faces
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
