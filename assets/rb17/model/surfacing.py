"""Quad tooling and panel returns on the physical three-dimensional coachwork mould."""
from bisect import bisect_right
from nose_section import LEADING_SECTION,shoulder
from functools import lru_cache
from math import acos, cos, sin, pi
from mathutils import Vector
from coachwork_master import (point, outer_coedge, parameters_at, skin_at, _across,
                            U_MIN, U_MAX, LONGITUDINAL)
from cockpit_package import interpolation, PLINTH_TIP, PLINTH_SHOULDER
from package import FRONT_AXLE,REAR_AXLE,FRONT_RADIUS,REAR_RADIUS
from exterior_details import lamp_outline, _service_loop_edges, lamp_brow_offset, SERVICE_SPAN_SAMPLES

from forebody_stations import installed_point

def ease(a,b,x):
    t=max(0.,min(1.,(x-a)/(b-a)))
    return t*t*(3-2*t)

def mix(a,b,t):
    return a+(b-a)*t

def affine(x, stations, values):
    i=max(0,min(len(stations)-2,bisect_right(stations,x)-1))
    return mix(values[i],values[i+1],(x-stations[i])/(stations[i+1]-stations[i]))

def bezier(curve,t):
    a,b,c,d=(Vector(v) for v in curve);u=1.-t
    return a*u**3+b*(3*t*u*u)+c*(3*t*t*u)+d*t**3

def divided(start,end,step):
    n=max(1,round((end-start)/step))
    return [round(mix(start,end,i/n),7) for i in range(n+1)]

# Rounded, drafted openings in each wheel housing. Each tool has four cubic
# edges. They can be edited independently of the underlying untrimmed mould.
F_AP=( ((-2.002,.252),(-1.844,.236),(-1.426,.299),(-1.191,.367)),
       ((-1.191,.367),(-1.024,.432),(-1.028,.558),(-1.175,.572)),
       ((-1.175,.572),(-1.380,.580),(-1.720,.574),(-1.885,.554)),
       ((-1.885,.554),(-1.985,.505),(-2.052,.280),(-2.002,.252)) )
R_AP=( ((1.224,.348),(1.430,.272),(1.776,.222),(1.976,.221)),
       ((1.976,.221),(2.032,.221),(2.036,.260),(2.038,.314)),
       ((1.996,.574),(1.860,.590),(1.465,.594),(1.240,.576)),
       ((1.240,.576),(1.112,.568),(1.008,.428),(1.224,.348)) )
REAR_END=(R_AP[1],((2.038,.314),(2.040,.384),(2.040,.452),(2.038,.520)),
          ((2.038,.520),(2.035,.556),(2.024,.572),(1.996,.574)))
def tool_point(curves,k,t):
    if curves is R_AP and k==1:
        cuts=(0.,.244,.782,1.)
        i=min(2,bisect_right(cuts,t)-1)
        return bezier(REAR_END[i],(t-cuts[i])/(cuts[i+1]-cuts[i]))
    return bezier(curves[k],t)
FBOX=(-2.156,-.984,.19,.69)
RBOX=(.973,2.141,.058,.69)
SERVICE=(-2.363,-1.196,0.,.19)
L0,L1=-2.446,-2.429
SLOTS=((-1.860,-.985),(1.455,2.040))
V0,V1=.858,.863
SHUTS=(-.804,1.330)
SHUT_HALF=.00085

@lru_cache(maxsize=1)
def lamp_uv():
    return tuple(parameters_at(x,y) for x,y in lamp_outline())

@lru_cache(maxsize=4096)
def lamp_cross(v):
    poly=lamp_uv();hits=[]
    for a,b in zip(poly,poly[1:]+poly[:1]):
        lo,hi=sorted((a[1],b[1]))
        if lo<=v<=hi and hi-lo>1e-8:
            hits.append(mix(a[0],b[0],(v-a[1])/(b[1]-a[1])))
    return (min(hits),max(hits)) if hits else None

_FRONT_INNER=interpolation(((-2.365,.205),(-2.14,.202),(-1.96,.205),(-1.75,.213),
                             (-1.57,.243),(-1.394,.294),(-1.27,.312),(-1.196,.337),
                             (-1.10,.376),(-.984,.415)))

@lru_cache(maxsize=65536)
def routed(s,v):
    """Redistribute cage rings on the same NURBS sheet around tool features."""
    u=s
    # Route the wheel bay's lower edge in the web between two separate holes.
    mid=.19
    if -2.41<s<-.935:
        factor=ease(-2.41,-2.365,s)*(1-ease(-.984,-.935,s))
        z=_across(u,_FRONT_INNER(s)[0])
        mid=mix(.19,max(.034,min(.26,z)),factor)
    vnative=affine(v,(0.,.19,.69,1.),(0.,mid,.69,1.))
    # Both sides of the folded fender outlet belong to the same tooling curve.
    for n,(lo,hi) in enumerate(SLOTS):
        weight=ease(lo-.045,lo+.065,s)*(1-ease(hi-.065,hi+.055,s))
        if not weight or v<=.69:continue
        t=(s-lo)/(hi-lo)
        # Front cut sweeps outboard->inboard at a crisp 45 deg elbow into mirror
        # base (studio-012); rear cut sweeps outboard->inboard aft of rear shutline
        # then runs longitudinally aft toward outer rear wing stay (studio-013).
        inset=(.040+.102*ease(.42,.64,t)) if n==0 else (.042+.106*ease(.06,.34,t)-.022*ease(.62,1.,t))
        lip=_across(u,outer_coedge(u).y-inset)
        lip=max(.724,min(.98,lip))
        w=mix(vnative,affine(v,(.69,V0,V1,1.),(.69,lip-.0013,lip+.0013,1.)),weight)
        vnative=w
    # Lamp is a traversing die. Longitudinal cage rows follow the two flanges.
    a,b=lamp_range()
    q=min(max(vnative,a+.00001),b-.00001)
    lo,hi=lamp_cross(q) or (L0,L1)
    fade=ease(a-.13,a,vnative)*(1.-ease(b,b+.05,vnative))
    lo=mix(L0,lo,fade);hi=mix(L1,hi,fade)
    if hi-lo<.00015:hi=lo+.00015
    anchor=max(-2.16,hi+.047)
    u=affine(s,(U_MIN,L0,L1,anchor),(U_MIN,lo,hi,anchor)) if s<anchor else s
    return u,vnative

@lru_cache(maxsize=1)
def lamp_range():
    vs=[v for s,v in lamp_uv()]
    return min(vs),max(vs)

@lru_cache(maxsize=65536)
def chart(s,v):
    u,t=routed(s,v)
    # Trim the clamshell for the detachable formed cassette. The editable
    # parent mould carries the common construction edge. This is a physical
    # 2.1 mm reveal measured across that surface.
    if v>.937 and -.923<s<1.110:
        blend=ease(-.923,-.883,s)*(1-ease(1.070,1.110,s))*ease(.937,1.,v)
        step=.0005
        rate=(point(u,t)-point(u,t-step)).length/step
        t-=blend*.0021/rate
    p=point(u,t)
    if p.x < -1.87:p.z+=lamp_brow_offset(p.x,p.y)
    for n,(lo,hi) in enumerate(SLOTS):
        if v>=V1 and lo<=s<=hi:
            t=(s-lo)/(hi-lo)
            f=ease(lo,lo+.10,s)*(1-ease(hi-.10,hi,s))
            step=.0082 if n==0 else .0095*(.55+.45*ease(.06,.34,t))
            p.z-=step*f*(1-ease(V1,1.,v))
    return p

def boundaries():
    a,b=lamp_range()
    S={U_MIN,U_MIN+.005,L0-.004,L0,L1,L1+.004,U_MAX-.008,U_MAX,
       SERVICE[0],SERVICE[1],PLINTH_TIP,-.883,1.070,2.170,-2.035,-1.115,1.145,2.005}
    S.update(v for v in LONGITUDINAL if v!=-2.308)
    S.update(p for rect in (FBOX,RBOX,SERVICE) for p in rect[:2])
    S.update(p for lo,hi in SLOTS for p in (lo,lo+.018,lo+.043,hi-.038,hi-.014,hi))
    S.update((-.997,-.960,-.925,-.905,1.105,1.129))
    # Use the same coedge subdivisions as the separately installed sidepod.
    from sidepod import COEDGE_STATIONS
    S={p for p in S if not -.883<p<1.070}
    S.update(COEDGE_STATIONS)
    S.add(RBOX[0]);S.add(SLOTS[1][0])
    for seam in SHUTS:S.update(round(seam+dx,7) for dx in (-.0042,-SHUT_HALF,SHUT_HALF,.0042))
    fixed=sorted(S);xs=[]
    for lo,hi in zip(fixed,fixed[1:]):
        if -.883<=lo<hi<=1.070:xs.append(lo)
        else:xs.extend(divided(lo,hi,.053)[:-1])
    xs.append(fixed[-1])
    vs={0.,.058,.19,.25,.40,.54,.615,.69,.75,.805,.832,
        V0,V1,.882,.899,.908,.918,.928,.937,1.,
        round(a+.00016,7),round(b-.00016,7)}
    return tuple(sorted(set(xs))),tuple(sorted(vs))

def in_rect(s,v,r):
    return r[0]<s<r[1] and r[2]<v<r[3]

class Half:
    def __init__(self,cage,sign,formed=False):
        self.cage=cage;self.sign=sign;self.formed=formed
    def vert(self,p):
        if not self.formed:
            p=installed_point(p)
        return self.cage.vertex((p[0],p[1]*self.sign,p[2]))
    def face(self,a,b,c,d,mat=0):
        ids=[self.vert(p) for p in (a,b,c,d)]
        if self.sign<0:ids.reverse()
        self.cage.quad(*ids,mat=mat)
    def strip(self,last,row,mat=0,closed=False):
        for j in range(len(last) if closed else len(last)-1):
            k=(j+1)%len(last);self.face(last[j],last[k],row[k],row[j],mat)

def edge_samples(xs,vs,box):
    a,b,c,d=box
    us=[x for x in xs if a<=x<=b];ws=[x for x in vs if c<=x<=d]
    sides=[[(u,c) for u in us],[(b,v) for v in ws],
           [(u,d) for u in reversed(us)],[(a,v) for v in reversed(ws)]]
    return [(p,k,j/(len(side)-1) if len(side)==2 else
             ((p[0]-side[0][0])/(side[-1][0]-side[0][0]) if k%2==0 else (p[1]-side[0][1])/(side[-1][1]-side[0][1])))
            for k,side in enumerate(sides) for j,p in enumerate(side[:-1])]

def shutline(h,corners):
    a,b,c,d=corners
    # A thin recessed elastomer and the opposing two moulded edge returns.
    def bed(p,q):
        r=p.lerp(q,.16)
        r.z-=.0015
        return r
    ia=bed(a,b);ib=bed(b,a);ic=bed(c,d);id_=bed(d,c)
    h.face(a,ia,id_,d);h.face(ia,ib,ic,id_,2);h.face(ib,b,c,ic)

def is_seam(x,root):
    return abs(x-root)<SHUT_HALF*.55

def little_outlet(h,corners):
    # Wheel-arch pressure-relief exit gill on side==2 (where corners run
    # +X->-X: b/c are FORE (-X) overhanging exit mouth facing aft, and a/d
    # are AFT (+X) flush painted silver ramp returning airflow cleanly).
    a,b,c,d=corners
    def bilinear(x,y):return a.lerp(b,x).lerp(d.lerp(c,x),y)
    # Elongated streamlined perimeter hugging the curved inner fender shoulder.
    rim=[bilinear(.05,.15),bilinear(.92,.22),bilinear(.95,.80),bilinear(.10,.82)]
    h.strip(corners,rim,closed=True)
    # Deep overhanging exit mouth forward (b/c = 0.0175), tapering smoothly
    # rearward into a flush painted exit ramp (a/d = 0.0008).
    inner=[v+Vector((0.,0.,-depth)) for v,depth in zip(
        rim,(.0008,.0175,.0165,.0008))]
    # Dark carbon exit port on forward edge (j==1: b->c), painted ramp walls aft/sides.
    for j in range(4):
        k=(j+1)%4
        mat=2 if j==1 else 0
        h.face(rim[j],rim[k],inner[k],inner[j],mat)

def cross2(a,b):
    return a.x*b.y-a.y*b.x

def on_boundary(centre,outer,loop):
    direction=outer-centre;hits=[]
    for start,end in zip(loop,loop[1:]+loop[:1]):
        edge=end-start;det=cross2(direction,edge)
        if abs(det)<1.e-12:continue
        diff=start-centre;fraction=cross2(diff,edge)/det;t=cross2(diff,direction)/det
        if -.000001<=t<=1.000001 and fraction>=0.:hits.append(fraction)
    if not hits:raise ValueError('Tool and surrounding mould do not intersect on a construction radial')
    return centre+min(hits)*direction

def mould_uv(p):
    return Vector(parameters_at(p[0],p[1]))

def on_mould(uv):
    return point(uv.x,uv.y)

def wheel_well(h,xs,vs,box,curves):
    samples=edge_samples(xs,vs,box)
    outside=[chart(*p) for p,k,t in samples]
    outer_uv=[Vector(routed(*p)) for p,k,t in samples]
    contour=[mould_uv(tool_point(curves,k,j/65)) for k in range(4) for j in range(65)]
    centre=sum(contour,Vector((0.,0.)))/len(contour)
    rims=[on_boundary(centre,p,contour) for p in outer_uv]
    trim=[on_mould(r) for r in rims]
    dirs=[(r-p)/max((a-b).length,.001) for r,p,a,b in zip(outer_uv,rims,outside,trim)]
    rounded=[p+.0085*d for p,d in zip(rims,dirs)]
    last=outside
    for depth in (.47,.82,1.):
        row=[on_mould(a.lerp(b,depth)) for a,b in zip(outer_uv,rounded)]
        for i,(_,side,t) in enumerate(samples):
            k=(i+1)%len(samples)
            corners=[last[i],last[k],row[k],row[i]]
            # Sculpted airflow-aligned wheel-bay extraction gills (4 front, 4 rear per studio-008/012/013).
            x=(row[i].x+row[k].x)*.5
            centres=((-1.76,-1.61,-1.46,-1.31) if box==FBOX else (1.44,1.58,1.72,1.86))
            notch=side==2 and depth==.82 and any(min(row[i].x,row[k].x)<c<=max(row[i].x,row[k].x) for c in centres)
            if box==RBOX and side==2 and is_seam((samples[i][0][0]+samples[k][0][0])*.5,SHUTS[1]):shutline(h,corners)
            elif notch:little_outlet(h,corners)
            else:h.face(*corners)
        last=row
    h.strip(last,trim,closed=True)
    for dx,drop,material in ((-.001,.004,0),(.001,.012,0),(.022,.062,1)):
        row=[]
        for p,dir,lip in zip(rims,dirs,trim):
            depth=1.
            if box==FBOX and lip.y<.415:
                # Two shallow lands in the inner return clear the upper
                # wishbone blades where they depart the monocoque clevises.
                out=max(0.,min(1.,(lip.y-.213)/(.652-.213)))
                leading=FRONT_AXLE+mix(-.110,.040,out)
                trailing=FRONT_AXLE+mix(.287,.040,out)
                d=min(abs(lip.x-leading),abs(lip.x-trailing))
                depth-=.95*(1.-ease(.071,.127,d))*(1.-ease(.356,.415,lip.y))
            q=on_mould(p+dx*depth*dir);q.z-=drop*depth;row.append(q)
        h.strip(last if drop!=.004 else trim,row,material,True);last=row

def service_panel(h,xs,vs):
    """Form the removable nose cover and its gasket in the parent mould's UV domain."""
    a,b,_,d=SERVICE
    us=[u for u in xs if a<=u<=b]
    ws=[v for v in vs if 0<=v<=d]
    boundary=([(a,v) for v in ws[:-1]]+[(u,d) for u in us[:-1]]+
              [(b,v) for v in reversed(ws)])
    outer=[Vector(routed(*uv)) for uv in boundary]
    physical=[chart(*uv) for uv in boundary]
    lip_in,lip_out=_service_loop_edges()
    support_in,support_out=_service_loop_edges(.0032)
    # The three design spans are the rounded front, shoulder and return to the
    # cockpit flange. Each has a corresponding side on the rectangular cage.
    # The fourth side follows the bonnet centreline into the wiper-plinth flange.
    corner_steps=5
    cuts=(0,corner_steps,len(boundary)-1-corner_steps,len(boundary)-1)
    nose,shoulder,tail=SERVICE_SPAN_SAMPLES
    tool_cuts=(0,nose,nose+shoulder,nose+shoulder+tail)
    def arc(points):
        lengths=[0.]
        for start,end in zip(points,points[1:]):
            lengths.append(lengths[-1]+(end-start).length)
        return [distance/lengths[-1] for distance in lengths]
    locations=[]
    for side in range(3):
        lo,hi=tool_cuts[side:side+2]
        distances=arc([Vector(p) for p in lip_in[lo:hi+1]])
        fractions=arc(physical[cuts[side]:cuts[side+1]+1])
        if side==0:
            # The leading corner turns sharply. Distribute its control edges by
            # distance on the die, independently of the fender's support loops.
            fractions=[j/corner_steps for j in range(corner_steps+1)]
        for fraction in (fractions[1:] if side else fractions):
            j=max(0,min(hi-lo-1,bisect_right(distances,fraction)-1))
            locations.append((lo+j,(fraction-distances[j])/(distances[j+1]-distances[j])))
    def tool(curve):
        return [mould_uv(Vector(curve[j]).lerp(Vector(curve[j+1]),weight)) for j,weight in locations]
    inside,outside=tool(lip_in),tool(lip_out)
    guard,backing=tool(support_in),tool(support_out)
    last=physical
    for weight in (.47,.80,1.):
        row=[on_mould(p.lerp(q,weight)) for p,q in zip(outer,backing)]
        h.strip(row,last);last=row
    # Both painted edges turn down into one recessed 1.66 mm elastomer joint.
    for fraction,drop,material in ((0.,0.,0),(.24,.0016,0),(.76,.0016,2),(1.,0.,0)):
        row=[on_mould(p.lerp(q,fraction))-Vector((0,0,drop)) for p,q in zip(outside,inside)]
        h.strip(row,last,material);last=row
    row=[on_mould(p) for p in guard]
    h.strip(row,last)
    # Four-sided Coons fill. Every row spans the entire cover to the inboard
    # edge. The rounded front retains ordinary quads through the centre seam.
    top=guard[cuts[1]:cuts[2]+1]
    left=guard[:corner_steps+1]
    right=list(reversed(guard[-corner_steps-1:]))
    along=arc([on_mould(uv) for uv in top])
    # Land the shared centre seam on the actual cassette nose. The short
    # installation stations either side of this junction prevent Catmull–Clark
    # from rounding a free boundary into the solid paint ahead of the plinth.
    spine=[mix(left[0].x,right[0].x,f) for f in along]
    tip=min(range(4,len(spine)-5),key=lambda i:abs(spine[i]-PLINTH_TIP))
    guides={0:spine[0],tip-2:PLINTH_TIP-.024,tip-1:PLINTH_TIP-.006,tip:PLINTH_TIP,
            tip+1:PLINTH_TIP+.006,tip+2:PLINTH_TIP+.016,tip+3:PLINTH_SHOULDER,len(spine)-1:spine[-1]}
    stops=sorted(guides)
    parameters=[along[j] for j in stops]
    positions=[guides[j] for j in stops]
    bottom=[Vector((affine(f,parameters,positions),0.)) for f in along]
    last=[on_mould(uv) for uv in bottom]
    for k in range(1,corner_steps+1):
        t=k/corner_steps;row=[]
        for j,u in enumerate(along):
            ruled=left[k].lerp(right[k],u)
            corners=left[0].lerp(right[0],u).lerp(left[-1].lerp(right[-1],u),t)
            uv=ruled+bottom[j].lerp(top[j],t)-corners
            # The boundary uses the literal common coedges, including at the
            # two end blocks. This preserves welded vertices after SubD.
            if k==corner_steps:uv=top[j]
            elif j==0:uv=left[k]
            elif j==len(along)-1:uv=right[k]
            row.append(on_mould(uv))
        h.strip(last,row);last=row


def _hanging_cheek(v):
    p=chart(U_MIN,v);t=ease(.785,.889,p.y)
    # The hanging cheek has a convex outer face and an inturned heel. The
    # lower section carries the transverse stay above its moulded edge.
    out=[]
    for dx,dy,drop in ((0,0,0),(.004,0,.004),(.014,.003,.009),(.038,.010,.014),
                        (.083,.024,.021),(.137,.040,.020),(.190,.060,.024)):
        f=dx/.19
        edge=ease(.849,.900,p.y)
        belly=.022*sin(pi*f)+.016*f
        offset=mix(.105*dy*t,belly,edge)
        out.append(p+Vector((dx*(1-.78*t),offset,-drop-.275*t*f**.79)))
    return out

def nose_folds(v):
    p=chart(U_MIN,v)
    outside=_hanging_cheek(v)
    # Keep the sculpted outer cheek, shoulder and fence attachments together.
    # The central hem turns around a full elliptical leading section.
    blend=shoulder(p.y)
    rows=[]
    for (dx,dz),cheek in zip(LEADING_SECTION,outside,strict=True):
        rows.append(cheek.lerp(p+Vector((dx,0.,dz)),blend))
    return rows

EDGE_ROLL=((.003,-.001,0),(.008,-.0015,0),(.019,-.0006,1))

def nose_roll(v):
    base=nose_folds(v)[-1]
    rotation=ease(.755,.900,chart(U_MIN,v).y)*pi/2
    return [base+Vector((depth*cos(rotation),-depth*sin(rotation),drop))
            for depth,drop,_ in EDGE_ROLL]

def rear_arch_edge(s):
    axle,r,rx=REAR_AXLE,REAR_RADIUS,.388
    top=chart(s,1.)
    x=top.x
    if axle-rx<=x<=axle+rx:
        a=(x-axle)/rx
        return Vector((x,top.y-.003,r+(r+.009)*(max(0.,1-a*a))**.5))
    if x<axle-rx:
        t=(x-1.070)/(axle-rx-1.070)
        return Vector((x,mix(.936,top.y-.003,t),mix(.282,r,t**2.7)))
    start=axle+rx;end=chart(U_MAX,1.).x;t=(x-start)/(end-start)
    # Wrap the painted rear fender arch tighter down and cleanly inboard
    # behind the rear tyre to meet the lower tail-light beam smoothly.
    return Vector((mix(start,2.198,t),mix(top.y-.003,.844,t**1.15),mix(r,.345,ease(0,.55,t))))


def body_sides(h,xs):
    from front_wheelhouse import form_wheelhouse
    formed=Half(h.cage,h.sign,formed=True)
    form_wheelhouse(formed,[s for s in xs if U_MIN<=s<=-.883],chart,nose_folds,nose_roll)
    us=[s for s in xs if 1.070<=s<=U_MAX]
    seam_cols={i for i,(s0,s1) in enumerate(zip(us,us[1:])) if is_seam((s0+s1)*.5,SHUTS[1])}
    def strip_with_seam(last,row,mat=0,off_last=Vector(),off_row=Vector(),seam_mat=2):
        for i in range(len(last)-1):
            a,b,c,d=last[i],last[i+1],row[i+1],row[i]
            if i in seam_cols:
                ia,ib=a.lerp(b,.16)+off_last,b.lerp(a,.16)+off_last
                id_,ic=d.lerp(c,.16)+off_row,c.lerp(d,.16)+off_row
                h.face(a,ia,id_,d,mat);h.face(ia,ib,ic,id_,seam_mat);h.face(ib,b,c,ic,mat)
            else:
                h.face(a,b,c,d,mat)
    h.cage.region="Rear arch"
    upper=[chart(s,1.) for s in us]
    lower=[rear_arch_edge(s) for s in us]
    last=upper
    last_off=Vector((0.,0.,-.0015))
    for f in (.05,.20,.49,.78,.946,1.):
        row=[]
        for a,b in zip(upper,lower):
            p=a.lerp(b,f);p.y+=min(.0065,max(0.,(a.z-b.z)*.065))*sin(pi*f)
            row.append(p)
        row_off=Vector((0.,-.0015*ease(0.,.25,f),-.0015*(1.-ease(0.,.35,f))))
        strip_with_seam(last,row,0,last_off,row_off,2)
        last=row;last_off=row_off
    h.cage.region="Rear arch return"
    for depth,down,mat in ((.0025,-.001,0),(.0055,-.0015,0),(.010,-.0006,1)):
        row=[p+Vector((0,-depth,down)) for p in lower]
        row_off=Vector((0.,-.0015*(1.-depth/.010),0.))
        strip_with_seam(last,row,mat,last_off,row_off,2 if mat==0 else mat)
        last=row;last_off=row_off

def fender_split(h,xs):
    for lo,hi in SLOTS:
        us=[s for s in xs if lo<=s<=hi];ends={}
        for v,sgn in ((V0,-1),(V1,1)):
            edge=[chart(s,v) for s in us];last=edge;ends[v]=[(edge[0],edge[-1])]
            frames=[]
            for s in us:
                u,w=routed(s,v)
                across=(point(u,min(1.,w+.0005))-point(u,max(0.,w-.0005))).normalized()
                along=point(u+.0005,w)-point(u-.0005,w)
                n=along.cross(across).normalized()
                toe=.50+.50*ease(lo,lo+.064,s)*(1-ease(hi-.066,hi,s))
                frames.append((across,n,toe))
            for d,z,mat in ((.0004,.0009,0),(.0009,.0028,0),(.0013,.0048,2)):
                row=[p+(across*(sgn*d)-n*z)*toe for p,(across,n,toe) in zip(edge,frames)]
                ends[v].append((row[0],row[-1]))
                before,after=(last,row) if sgn<0 else (row,last)
                for i,(s0,s1) in enumerate(zip(us,us[1:])):
                    a,b,c,d=before[i],before[i+1],after[i+1],after[i]
                    if is_seam((s0+s1)*.5,SHUTS[1]):
                        e,f=a.lerp(b,.16),b.lerp(a,.16)
                        g,j=d.lerp(c,.16),c.lerp(d,.16)
                        h.face(a,e,g,d,mat);h.face(e,f,j,g,mat);h.face(f,b,c,j,mat)
                    else:h.face(a,b,c,d,mat)
                last=row
        for k,mat in enumerate((0,0,2)):
            a,b=ends[V0][k],ends[V1][k];c,d=ends[V0][k+1],ends[V1][k+1]
            h.face(b[0],a[0],c[0],d[0],mat)
            h.face(a[1],b[1],d[1],c[1],mat)

def make_skin(coll,paint,inner,with_details=True):
    from body import Cage
    xs,vs=boundaries(); cage=Cage()
    for sign in (1,-1):
        h=Half(cage,sign);lamp_a,lamp_b=lamp_range();cage.region="Upper skin"
        for i,(s,t) in enumerate(zip(xs,xs[1:])):
            m=(s+t)*.5
            for j,(v,w) in enumerate(zip(vs,vs[1:])):
                q=(v+w)*.5
                if any(in_rect(m,q,r) for r in (FBOX,RBOX,SERVICE)):continue
                if L0<m<L1 and lamp_a<q<lamp_b:continue
                if V0<q<V1 and any(a<m<b for a,b in SLOTS):continue
                corners=[chart(s,v),chart(t,v),chart(t,w),chart(s,w)]
                if is_seam(m,SHUTS[0]) or (q>=RBOX[3] and is_seam(m,SHUTS[1])):shutline(h,corners)
                else:h.face(*corners)
        cage.region="Front duct";wheel_well(h,xs,vs,FBOX,F_AP)
        cage.region="Rear duct";wheel_well(h,xs,vs,RBOX,R_AP)
        cage.region="Bonnet";service_panel(h,xs,vs)
        cage.region="Wheel ejector";fender_split(h,xs)
        cage.region="Front coaming"
        nose=[nose_folds(v) for v in vs]
        for i in range(len(nose[0])-1):
            for j,(a,b) in enumerate(zip(nose,nose[1:])):
                mat=0 if i<4 or (a[0].y+b[0].y)*.5>.730 else 2
                h.face(a[i],b[i],b[i+1],a[i+1],mat)
        last=[section[-1] for section in nose]
        turned=[nose_roll(v) for v in vs]
        for k,(_,_,material) in enumerate(EDGE_ROLL):
            row=[a[k] for a in turned];h.strip(last,row,material);last=row
        body_sides(h,xs)
        cage.region="Rear coaming"
        last=[chart(U_MAX,v) for v in vs]
        top=last
        # Crisp tight painted silver rolled trailing rim along the upper rear
        # clamshell edge so the rear tyre bay remains cleanly open beneath it.
        for d,side,drop,mat in ((.004,.001,.003,0),(.014,.004,.011,0),(.028,.010,.021,0),
                                (.044,.018,.030,0),(.062,.028,.036,1)):
            row=[p+Vector((-d*(1.-.45*ease(.82,.93,p.y)),-side*(.35+1.45*ease(.62,.94,p.y)),-drop*(1.+2.20*ease(.82,.93,p.y)))) for p in top]
            h.strip(list(reversed(last)),list(reversed(row)),mat);last=row
    from wheel_tub import make_front_tubs
    make_front_tubs(coll,inner)
    obj=cage.object('Coachwork • faired silver clamshells, coamings and wheelhouses',[paint,inner,inner],coll,1)
    obj['rb17CoachworkCage']=True;obj['rb17WheelClearance']=True
    obj['rb17OnInstalledMould']=True
    return obj
