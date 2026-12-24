"""Full-resolution road and apron triangulation in metres.

Only the racing surface has a rectangular topology. The rest is one
triangulation of the ground plane, including pits, links and shared runoff.
There is no projection of the hairpin normals across a gravel trap.
"""
import sys
import numpy as np
import cv2
import shapely as sh
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.spatial import Delaunay, cKDTree
from scipy import sparse
from sources import SURVEY
from junctions import junction, strip_rows, shape
from pitheight import measured, open_project, surface
from relief_map import sample as ground, Z, GAP
from ribbon import signed_steps
from straights import ease
from alignment import speed
from pit_controls import bus
import footings

ROAD, SHOULDER = 13, 4
COLUMNS = ROAD+2*SHOULDER
# Three facets up the kerb, a fourth for its outside return.
STEP = np.array([.22,.8,1.,1.])
RAISE = np.array([.16,.92,1.,0.])
FALL = .115


def load(name,what):
    return dict(np.load(SURVEY/f'{name}-{what}.npz'))


def smooth(x,sig):
    return gaussian_filter1d(x,sig,axis=0,mode='wrap')


def signed_area(xy,faces):
    a,b,c = (xy[i] for i in faces.T)
    return (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])


def garage_plane(walls,legs):
    # A garage front is the actual limit of the working lane. Lighting,
    # walls and cars all need the same endpoints and the grade at its
    # doors, particularly at Spa where the two roads are at different levels.
    bays = np.flatnonzero(walls['tag']=='garage')
    if not len(bays):
        return None
    i = int(bays[0])
    first = sum(walls['size'][:i])
    start,end = walls['xy'][[first,first+walls['size'][i]-1]]
    length = np.linalg.norm(end-start)
    axis = (end-start)/length
    normal = np.array([axis[1],-axis[0]])
    samples = []
    for leg in legs.values():
        u = (leg['R']-start)@axis
        v = (leg['R']-start)@normal
        idx = (abs(v)<1.1)&(u>2)&(u<length-2)
        h = leg['H'][:,0]
        samples.append(np.column_stack((u[idx],h[idx])))
    s,z = np.vstack(samples).T
    if len(z)<length*.6:
        raise ValueError('Check location of pit building against the working lane')
    slope,level = np.polyfit(s,z,1)
    if np.percentile(abs(z-level-s*slope),95)>.16:
        raise ValueError('Check garage grade')
    return i,start,axis,normal,length,level,slope


class Course:
    def __init__(self,name):
        self.name = name
        self.t = load(name,'stations')
        self.kerb = load(name,'kerbs')
        self.wall = load(name,'walls')
        self.legs = measured(name)
        self.join = junction(name,self.legs)
        self.h = load(name,'heights')['H']
        self.garage = garage_plane(self.wall,self.legs)
        self.n = len(self.h)
        self.pit_axis = cKDTree(np.vstack([leg["path"] for leg in self.legs.values()]))
        self.limits = sh.Polygon(self.t['L'],[self.t['R']])
        self.pits = [sh.Polygon(np.vstack((v['L'],v['R'][::-1]))) for v in self.legs.values()]
        for p in [self.limits,*self.pits]:
            if not p.is_valid:
                raise ValueError(f'{name} pavement: {sh.is_valid_reason(p)}')

    def shoulder(self,key):
        i = int(key=='R')
        sign = 1-2*i
        p = self.t[key]
        N = self.t['N']
        w = self.kerb[key]
        # Where a kerb ends, retain non-degenerate triangles on the flush
        # shoulder. Bound every station by the actual convergence of both
        # adjacent cross-sections (especially the inner end of La Source).
        fwd = signed_steps(p,N)
        unit = signed_steps(p+N*sign,N)
        reach = np.clip((fwd-.04)/np.maximum(fwd-unit,.001),.15,3.5)
        reach = minimum_filter1d(reach,3,mode='wrap')
        target = .97+.35*(self.name=='spa')
        gap = self.pit_axis.query(p,distance_upper_bound=6)[0]
        target = smooth(.34+(target-.34)*ease((gap-2.8)/2.85),2.3)
        support = smooth(maximum_filter1d(w,5,mode='wrap'),1.2)
        default = np.maximum(w,target*(1-ease(support/.57)))
        span = np.minimum(np.maximum(.42,default),reach-FALL)
        if span.min()<=.09:
            raise ValueError(f'{key} shoulder fold at {span.argmin()} ({span.min()})')
        y = self.kerb['height'+key]
        y = y*np.minimum(1,span/np.maximum(.01,w))
        d = span[:,None]*STEP + [0,0,0,FALL]
        # Continue the measured edge grade into the first part of the
        # shoulder. Reduce steep banking as the surface leaves the road.
        base = self.h[:,::sign]
        slope = (base[:,-1]-base[:,-3])*6/self.t['edges'].sum(1)
        slope = smooth(slope,1.17).clip(-.175,.195)
        h = base[:,[-1]] + slope[:,None]*d*(1-.20*d) + y[:,None]*RAISE
        # Brünnchen II. The pale concrete lead-in is almost flat up
        # to the striped block, which takes nearly all the rise.
        if key=='L' and self.name in ('nordschleife','nurburgring24h'):
            ledge = w>1.97
            h[ledge,:2] -= y[ledge,None]*[.16,.28]
        if (span+.03<w).any():
            print(key,'limited width',np.sum(span+.03<w),'min fraction',round((span/np.maximum(w,.01)).min(),2))
        if np.min(signed_steps(p+N*(d[:,[-1]]*sign),N))<.019:
            raise ValueError('reversed outer shoulder')
        return span,d,h

    def deck(self):
        l,dl,hl = self.shoulder('L')
        r,dr,hr = self.shoulder('R')
        pos = np.column_stack((-dr[:,::-1]-self.t['edges'][:,[1]],
                    np.linspace(-self.t['edges'][:,1],self.t['edges'][:,0],ROAD,axis=1),
                    dl+self.t['edges'][:,[0]]))
        # National and local coordinates differ by a uniform projection
        # scale at a section. Maintain the observed positions of its ends.
        grid = speed(self.t['L']-self.t['R'])/self.t['edges'].sum(1)
        xy = self.t['path'][:,None,:]+(pos*grid[:,None])[:,:,None]*self.t['N'][:,None,:]
        h = np.column_stack((hr[:,::-1],self.h,hl))
        pavement = sh.Polygon(xy[:,-1],[xy[:,0]])
        if not pavement.is_valid:
            raise ValueError(f'{self.name} shoulder: {sh.is_valid_reason(pavement)}')
        sh.prepare(pavement)
        return pavement,xy,h,pos,np.column_stack((l,r))


def core_faces(n):
    row = np.arange(n*COLUMNS,dtype=np.int32).reshape(n,COLUMNS)
    a,b = row[:,:-1].ravel(),np.roll(row,-1,axis=0)[:,:-1].ravel()
    return np.stack((a,b,b+1,a,b+1,a+1),axis=1).reshape(-1,3)


def rings(site):
    """Footprint for terrain coverage. Wall ray distances are used only
    to allocate ground. Include the actual wall curves and branch polygons.
    """
    t,w = site.t,site.wall
    for side,sign in zip('LR',[1,-1]):
        d = w['d'+side]
        # Across a gate the first hit may be on a different road.
        robust = maximum_filter1d(minimum_filter1d(d,11,mode='wrap'),11,mode='wrap')
        edge = t[side]+t['N']*(sign*np.clip(robust,3.3,91.))[:,None]
        yield np.vstack((edge,edge[:1],t[side][:1],t[side][::-1]))
    for p in site.pits+site.join.pavement:
        yield np.asarray(p.exterior.coords)
    # A large bed can sit behind more than one approach. Perpendicular
    # rays from those approaches can leave a hole in its middle (GP
    # final bend). The entire measured bed belongs to the apron.
    from ground_cover import GRASS
    from runoff import runoffs
    from bands import shapes
    for fields in (runoffs(site), shapes(site.name)):
        for tone,outline in fields:
            if tone!=GRASS:
                yield outline


class Extent:
    """One-metre occupancy only for point placement and skirt depth.
    No material or road edge is inferred from this raster.
    """
    def __init__(self,site):
        path = site.t['path']
        self.origin = np.floor(path.min(0))-150
        size = (np.ceil(path.max(0))-self.origin+150).astype(int)
        mask = np.full(size[::-1],255,'u1')

        def raster(p):
            return np.rint(p-self.origin).astype('i4')
        for q in rings(site):
            cv2.fillPoly(mask,[raster(q)],0)
        cv2.polylines(mask,[raster(path)],True,0,18)
        w = site.wall
        walls = np.split(raster(w['xy']),np.cumsum(w['size'])[:-1])
        cv2.polylines(mask,walls,False,0,4)
        # Fill small slivers between adjacent gates or diverging normals.
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
        self.field = cv2.distanceTransform(mask,cv2.DIST_L2,5)

    def reach(self,xy):
        i,j = np.rint(xy-self.origin).astype(int).T
        return self.field[j,i]

    def lattice(self):
        # Stagger the rows, so a square cell does not have two nearly
        # equally good diagonals. Split the grid into three density levels.
        step = 2.4
        ny,nx = self.field.shape
        for k in range(0,ny,100):
            yy,xx = np.nonzero(self.field[k:k+100]<=12)
            if not len(xx):
                continue
            yy += k
            keep = np.flatnonzero((xx%2==0)&(yy%2==0))
            x,y = xx[keep],yy[keep]
            # Resample on a triangular lattice at 1.2 m. The first grid
            # is just a cheap way to reject empty parts of a map.
            row = np.rint(y/(step*.8660254)).astype(int)
            col = np.rint(x/step-.5*(row%2)).astype(int)
            coarse = np.unique(row*65536+col)
            i,j = np.divmod(coarse,65536)
            for u,v in [(0,0),(1,0),(0,1),(1,1)]:
                a = 2*i+u
                b = 2*j+i%2+v
                yield np.column_stack((b+.5*(a%2),a*.8660254))*(step*.5)+self.origin,u+2*v


def pit_faces(site,points=None):
    """The Spa wall separates two roads with different vertical profiles.

    Follow the actual taper of the tyre belt into the primary wall,
    including the rail beyond the pit exit. Keep the change of level
    between the two collision faces even at the narrowest point.
    """
    base,x,y = np.array(bus((0,0,0,0),(1,0,0,0),(0,1,0,0)))[:,:2]
    axes = np.vstack((x-base,y-base))
    w = site.wall
    runs = dict(zip(w['tag'],np.split(w['xy'],np.cumsum(w['size'])[:-1])))
    def face(*names):
        curve = (np.vstack([runs[k] for k in names])-base)@axes.T
        # Trim the return around the hairpin at the furthest point.
        curve = curve[:curve[:,0].argmax()+1]
        if np.diff(curve[:,0]).min() < -.01:
            raise ValueError('Recheck the pit wall direction')
        return np.interp(u,*curve.T)
    if points is None:
        u = np.arange(-157.,356.)
    else:
        u,v = ((points-base)@axes.T).T
    front = face('entry belt','primary pit wall','hairpin rail')
    back = face('pit lane face','grandPrix-L585')
    if points is None:
        return [base+np.column_stack((u,q))@axes for q in (front-.075,back+.075)]
    # The race shoulder follows the race edge. Across the wall the
    # measured pit plane takes over. Fade along the two approaches.
    race = ease((u+157)/58)*ease((355-u)/23)*ease((v-front+.35)/.23)*ease((-v-6)/1.2)
    lane = ease((u+157)/58)*ease((336-u)/10)*ease((back-v+.35)/.23)*ease((v-back+2)/.85)
    return race,lane


def samples(site,extent,deck,edge):
    chunks = []
    near = cKDTree(edge)
    pits = site.pit_axis
    islands = [p for pair in site.join.islands for p in pair]
    splitter = cKDTree(np.vstack(islands)) if islands else None
    for q,level in extent.lattice():
        q = q[extent.reach(q)<10.8]
        if not len(q):
            continue
        q = q[~sh.contains_xy(deck,q[:,0],q[:,1])]
        d = near.query(q,distance_upper_bound=4.2)[0]
        inside = (d<2.9)|(pits.query(q,distance_upper_bound=5.2)[0]<5.2)
        if splitter is not None:
            inside |= splitter.query(q,distance_upper_bound=1.9)[0]<1.9
        use = (d>.67)&(inside|(level==0))
        if np.any(use):
            chunks.append(q[use])
    vertices = np.unique(np.vstack(chunks),axis=0)
    # Give the fast lanes two supports across their width, including in
    # places where they are squeezed against a retaining wall. Keep only
    # one set where approaches overlap. No raised step at the merge.
    insert = []
    for leg in site.legs.values():
        if site.name=='spa' and leg is site.legs['grandPrix']:
            insert.extend(pit_faces(site))
        for u in (-1.65,0.,1.65):
            insert.append(leg['path']+u*leg['N'])
    placed = []
    for p in insert:
        p = p[~sh.contains_xy(deck,p[:,0],p[:,1])]
        p = p[near.query(p)[0]>.6]
        if placed:
            p = p[cKDTree(np.vstack(placed)).query(p)[0]>.7]
        placed.append(p)
    supports = np.vstack(placed)
    vertices = np.vstack((vertices[cKDTree(supports).query(vertices)[0]>.67],supports))
    for pair in site.join.islands:
        l,r = strip_rows(pair)
        strip = np.linspace(l,r,9,axis=1).reshape(-1,2)
        strip = strip[(~sh.contains_xy(deck,*strip.T))&(near.query(strip)[0]>.42)]
        # Sub-metre cells between the two colour bands.
        keep = cKDTree(strip).query(vertices)[0]>.52
        vertices = np.vstack((vertices[keep],strip))
    # Protect all constrained edges explicitly. Empty diametral disks
    # guarantee these edges belong to the Delaunay triangulation.
    other = np.roll(edge.reshape(2,-1,2),-1,axis=1).reshape(-1,2)
    tree = cKDTree(vertices)
    hits = tree.query_ball_point((edge+other)*.5,speed(edge-other)*.5+.06)
    drop = np.array([i for ids in hits for i in ids],np.int32)
    return np.delete(vertices,np.unique(drop),axis=0)


def apron(deck,rim,extra):
    xy = np.vstack((rim,extra))
    faces = Delaunay(xy-xy[0]).simplices
    a,b,c = (xy[v] for v in faces.T)
    # Edges on the outer boundary are at most two normal lattice steps
    # long. Reject the convex hull spanning the infield and all holes.
    short = np.maximum.reduce([speed(a-b),speed(b-c),speed(c-a)])<4.90
    # Qhull can report a collinear triple on the exterior lattice.
    # Cull these here so boundary validation also sees any interior gap.
    short &= signed_area(xy,faces)>.0005
    center = (a[short]+b[short]+c[short])/3
    outside = ~sh.contains_xy(deck,center[:,0],center[:,1])
    return xy,faces[short][outside]


def edge_values(site,xy):
    edges = site.t['L'],site.t['R']
    length = site.t['length']
    n = site.n
    near = cKDTree(np.vstack(edges)).query(xy)[1]
    right = near>=n
    # Nearest point on either adjoining edge segment.
    p = np.vstack(edges)
    idx = near%n
    ids = (idx[:,None]+[-1,0])%n+n*right[:,None]
    ends = (ids+1)%n+n*right[:,None]
    a = p[ids]
    direction = p[ends]-a
    u = (((xy[:,None]-a)*direction).sum(2)/(direction**2).sum(2)).clip(0,1)
    sep = np.linalg.norm(xy[:,None]-a-direction*u[:,:,None],axis=2)
    ok = np.arange(len(ids)),(sep[:,1]<sep[:,0]).astype(int)
    i,j,t,d = ids[ok],ends[ok],u[ok],sep[ok]
    w = site.t['edges'].T.ravel()
    h = site.h[:,[-1,0]].T.ravel()
    h2 = site.h[:,[-3,2]].T.ravel()
    z = h[i]+(h[j]-h[i])*t
    slope = ((z-(h2[i]+(h2[j]-h2[i])*t))*6/site.t['edges'][i%n].sum(1)).clip(-.175,.195)
    lat = (w[i]+(w[j]-w[i])*t+d)*np.where(right,-1,1)
    return (i%n+t)/n*length,lat,d,z,slope


def pit_influence(site,xy):
    h = np.zeros(len(xy))
    weight = h.copy()
    for leg in site.legs.values():
        path = leg['path']
        lim = leg['edges'].max()+4
        dist,i = cKDTree(path).query(xy,distance_upper_bound=lim)
        sub = np.flatnonzero(dist<lim)
        if not len(sub):
            continue
        s,d,t = open_project(leg,xy[sub],i[sub])
        end = len(path)-1
        width = np.interp(s,np.arange(len(path)),leg['edges'].sum(1))
        fade = ease((s+1)/3)*ease((end+1-s)/3)
        off = np.maximum(-t,t-1)*width
        influence = (1-ease(off/3.5))*fade
        z = surface(leg['H'],s.clip(0,end),t.clip(0,1))
        weight[sub] += influence
        h[sub] += influence*z
    return h/np.maximum(weight,.00001),weight.clip(0,1)


def deck_support(site,s,d,e):
    """On a road overpass the bare-earth model represents the lower road.

    Limits follow the upper abutments in the DOP, including the hard
    shoulders and the ends of the parapets. Transition beyond the face
    and into the approaches. Leave the actual sampled pavement alone.
    """
    mask = np.zeros_like(e)
    if site.name not in ('nordschleife','nurburgring24h'):
        return mask
    # station index, first..last, reach beyond paint on each side
    forest = [(152,198,6,6), (1897,1941,2,2), (7997,8036,4,4),
              (17866,17910,5,5), (20710,20750,13,4)]
    if site.name=='nurburgring24h':
        spans = [(455,501,15,5), (913,962,10,12), (2769,2815,12,12)]
        spans.extend((a+4261,b+4261,l,r) for a,b,l,r in forest)
    else:
        spans = forest
    k = s*(site.n/site.t['length'])
    for a,b,left,right in spans:
        ids = np.flatnonzero((k>a-9)&(k<b+9))
        radius = np.where(d[ids]>0,left,right)
        mask[ids] = (ease((k[ids]-a+9)/9)*ease((b+9-k[ids])/9)
                     *ease((radius+3-e[ids])/3))
    return mask


def grade(site,xy,f,hrim,buffer):
    m = len(hrim)
    p = xy[m:]
    s,d,e,ref,slope = edge_values(site,p)
    z,gap = ground(p,(Z,GAP)).T
    # The laser ground class can drop to a road under a bridge.
    # Limit variation with distance from the two measured pavements.
    pit,weight = pit_influence(site,p)
    flat = ref+slope*np.minimum(e,3.)*(1-.14*np.minimum(e,3.))
    residual = np.nan_to_num(z-flat)
    limit = .10+np.maximum(e-1.,0)*.14+buffer*.25
    # Behind the barriers real cuttings can be very steep. Farther
    # from pavement trust ground returns on those slopes as well.
    # Across wide gravel beds, missing returns under track furniture
    # must not drag the surface down to a road tens of metres away.
    coverage = np.exp(-np.maximum(0.,gap-1.)/4.)
    coverage += (1-coverage)*ease((e-22)/30)
    confidence = coverage*np.maximum(1/(1+(np.abs(residual)/limit)**6),ease((e-10)/12))
    support = deck_support(site,s,d,e)*(1-weight)
    confidence *= 1-support
    z = flat+confidence*residual
    z = z*(1-weight)+pit*weight
    lock = np.zeros(len(p))
    if site.name=='spa':
        front,back = pit_faces(site,p)
        back *= ease(weight/.72)
        z += front*(flat-z)+back*(pit-z)
        lock = front+back
    elif site.name=='nurburgring24h':
        # The service tunnel beside the final turn is below the bed.
        # The ground model drops five metres behind its retaining wall.
        # Continue the measured top of the gravel to the wall footing.
        k = s*(site.n/site.t['length'])
        lock = ease((k-25083)/27)*ease((25172-k)/26)*ease((d-24.)/4)*ease((38.-d)/5)
        top = site.t['datum']+np.interp(k,[25083,25110,25138,25172],[341.30,341.43,341.56,341.58])
        z += lock*(top+.015*(d-30)-z)
    anchor = np.r_[hrim,z]
    edges = np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    i,j = edges.T
    length = speed(xy[i]-xy[j])
    score = 1/length.clip(.33)
    g = sparse.csr_matrix((score,(i,j)),(len(xy),len(xy)))
    g = g+g.T
    denom = g.sum(1).A1.clip(.001)
    # Relax only the shoulder and runoff, using a screened Laplacian.
    # The high-frequency signal of the measured through lane is retained.
    freeze = ((weight>.99)&(e>.86))|(lock>.999)
    rest = np.clip(.21*confidence+.08+.69*weight,.1,.985)
    rest[freeze] = 1.
    h = anchor.copy()
    for _ in range(8):
        mean = (g@h)/denom
        h[m:] = mean[m:]+(anchor[m:]-mean[m:])*rest
    # Bound isolated height spikes against their neighbours without
    # straightening the profile along a sustained hill.
    off = np.maximum(.14*length,.08)+.13*length
    for _ in range(7):
        diff = h[j]-h[i]
        edit = np.sign(diff)*np.maximum(0,abs(diff)-off)*score
        change = np.bincount(i,edit,minlength=len(xy))-np.bincount(j,edit,minlength=len(xy))
        h[m:] += (change/denom)[m:]*(1-.89*weight)
    h[m:] += support*(flat-h[m:])
    h[m:] += lock*(z-h[m:])
    if site.garage is not None:
        _,start,axis,normal,length,level,grade = site.garage
        u,v = (p-start)@axis,(p-start)@normal
        amount = ease((u+4)/4)*ease((length+4-u)/4)*ease((v+2.5)/2.5)*ease((17-v)/7)
        h[m:] += (level+u*grade-h[m:])*amount
    # Preserve both levels where a pit barrier stands between roads.
    # Protect the edge rows and the full width of every measured pit.
    # The influence of a pit extends another 3.5 m beyond its edge.
    # Let the rail carry a narrow ledge on this bank, even where the
    # height grid descends to another road just behind the pit.
    free = ease((e-.6)/1.3)*ease((1-weight)/.09)*(1-lock)
    return s,d,h,free


def splitter(site,p):
    lift = np.zeros(len(p))
    for pair in site.join.islands:
        l,r = strip_rows(pair)
        polygon = shape(l,r[::-1])
        sh.prepare(polygon)
        k = np.flatnonzero(sh.contains_xy(polygon,*p.T))
        # Low rounded kerbs either side of the concrete. The ungridded
        # laser sees a 4–6 cm rise above the adjacent asphalt. Some of
        # the broad rise is already present in the ground interpolation.
        distance = sh.distance(sh.points(p[k]),polygon.boundary)
        lift[k] = np.maximum(lift[k],.042*ease(distance/.71))
    return lift


def boundary(f):
    ids = np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    code = ids.min(1).astype(np.int64)*2**32+ids.max(1)
    a,i,count = np.unique(code,return_index=True,return_counts=True)
    if count.max()>2:
        raise ValueError('non-manifold face')
    return ids[i[count==1]]


def assemble(name):
    site = Course(name)
    n = site.n
    deck,q,h,d,widths = site.deck()
    rim = np.vstack((q[:,0],q[:,-1]))
    hrim = np.r_[h[:,0],h[:,-1]]
    region = Extent(site)
    print(name,'area km²',round((region.field<=2).sum()/1.e6,3),flush=True)
    extras = samples(site,region,deck,rim)
    print(name,'extra vertices',len(extras),flush=True)
    xy,f = apron(deck,rim,extras)
    k = n*2
    bnd = boundary(f)
    rim_edges = bnd[np.min(bnd,axis=1)<k]
    outer = bnd[np.min(bnd,axis=1)>=k]
    if len(rim_edges)!=k or rim_edges.max()>=k or len(np.unique(rim_edges[:,0]))!=k:
        raise ValueError(f'broken shoulder: {len(rim_edges)} of {k}, {rim_edges.max()}')
    clear = region.reach(xy[np.unique(outer)])
    if clear.min()<7.5:
        raise ValueError(f'hole in the apron, distance {clear.min()}')
    m = region.reach(extras)
    # Weight on the surrounding terrain. Reach the original heightmap
    # before the first open edge, with no hard slope at either end.
    shelf = ease((m-1.55)/5.8)
    s,lat,high,free = grade(site,xy,f,hrim,m)
    if site.join.islands:
        high[k:] += splitter(site,extras)
        h += splitter(site,q.reshape(-1,2)).reshape(h.shape)
    area = signed_area(xy,f)
    if area.min()<.0005:
        raise ValueError(f'flat triangle {area.min()}')
    print('apron',len(f),'triangles, min double area',round(area.min(),4),
          'outer min reach',round(float(clear.min()),2),flush=True)
    # Remap apron faces to the two actual rows of shared vertices in the
    # core before packing the file. No separate flange or overlapping sheet.
    ids = np.arange(n*COLUMNS,dtype=np.int32).reshape(n,COLUMNS)
    index = np.r_[ids[:,0],ids[:,-1],np.arange(len(extras),dtype=np.int32)+ids.size]
    points = np.vstack((q.reshape(-1,2),extras))
    faces = np.vstack((core_faces(n),index[f]))
    # A cross-section through raw terrain is useful in open runoff.
    # Bridge decks, thin verges and pit roads use their own surfaces.
    wall = site.wall['xy']
    ws,wd,we,_,_ = edge_values(site,wall)
    exposed = ease((we-3.)/3)*ease((site.pit_axis.query(wall)[0]-7.)/4)
    exposed *= 1-deck_support(site,ws,wd,we)
    base,slope,weight = footings.fit(site.wall,points,np.r_[h.ravel(),high[k:]],faces,exposed)
    footings.bench(site.wall,base,slope,weight,extras,high[k:],free*(1-shelf))
    np.savez(SURVEY/f'{name}-mesh.npz',span=widths,pos=d,deck=q,height=h,extra=extras,wallBase=base,
             high=high[k:],station=s,lat=lat,shelf=shelf,faces=index[f],outer=index[outer])


if __name__=='__main__':
    for name in sys.argv[1:]:
        assemble(name)
