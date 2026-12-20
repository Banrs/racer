"""Hand-set gravel traps, grass ribbons and paved shoulders.

'patch' controls are local metres in a rotated grid. Groups delimited by
| are fair curves. A straight chord joins consecutive groups, including
the last and first. A single coordinate defines a sharp corner.

'strip' controls are (station, inner, outer), measured outwards from a
finished paint edge in metres. Use only when the edge normals do not
cross. Shape-preserving interpolation keeps narrow grass strips intact.
"""
import numpy as np
import shapely as sh
from scipy.interpolate import PchipInterpolator
from pit_controls import plate
from junctions import line


def numbers(seq):
    return np.array([tuple(map(float,p.split(','))) for p in seq.split()])


class Plan:
    def __init__(self,site):
        self.site = site
        self.items = []

    def add(self,tone,path,detail):
        region = sh.Polygon(path)
        if not region.is_valid or region.area < .1:
            raise ValueError(f'{self.site.name} {detail}: {sh.is_valid_reason(region)}')
        self.items.append((tone,path))

    def patch(self,*axes):
        frame = plate(*axes)
        def draw(tone,outline):
            parts = []
            for segment in outline.split('|'):
                p = numbers(segment)
                if len(p)==1:
                    parts.append(np.array(frame((*p[0],0,0)))[:,:2])
                else:
                    parts.append(line(frame,*p,step=.48))
            self.add(tone,np.vstack(parts),outline)
        return draw

    def flush(self,side,tone,start,end,reach,track=None):
        # End a bed at the ACTUAL painted edge or the back of a kerb.
        # Its texture extends under the opaque road by two filter cells.
        self.strip(side,tone,f'{start},-1,{reach} {end},-1,{reach}',track)

    def strip(self,side,tone,controls,track=None):
        t = self.site.t if track is None else track
        s,lo,hi = numbers(controls).T
        if np.any(hi<lo):
            raise ValueError(f'Inverted {controls}')
        u = np.arange(s[0],s[-1]+.1,.5)
        if u[-1]!=s[-1]:
            raise ValueError('Use half metre station endpoints')
        bounds = PchipInterpolator(s,np.stack([lo,hi],axis=1))(u)
        # Interpolate observations in world space. Avoid forcing a feature
        # across a timing line through an arbitrary longitudinal zero.
        k = np.floor(u).astype(int)
        f = u[:,None]-k[:,None]
        def interp(p):
            return p[k%len(p)]*(1-f)+p[(k+1)%len(p)]*f
        edge = interp(t[side])
        normal = interp(t['N'])*(1 if side=='L' else -1)
        a,b = (edge[None]+normal[None]*bounds.T[:,:,None]).round(6)
        self.add(tone,np.vstack((a,b[::-1])),(side,controls))


def runoffs(site):
    plan = Plan(site)
    if site.name=='spa':
        from spa_beds import belgium
        belgium(plan)
    elif site.name=='sarthe':
        from sarthe_beds import france
        france(plan)
    else:
        from ring_beds import eifel
        eifel(plan)
    return plan.items
