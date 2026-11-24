"""2026 RB17 formed composite sidepod cassette, in metres.

Each half is one editable Catmull-Clark cage. The outer deck, louvre lands,
rolled sill, recess, housing return and fork share control edges. Six physical
cuts are pressed into the shell. The upper extraction slot opens on a different
face of the same mould. No image coordinates enter this construction.
"""
from bisect import bisect_right
from functools import lru_cache
from math import sin, pi
import bpy
from mathutils import Vector
from coachwork_master import outer_coedge, point as clamshell

FORE, AFT = -.883, 1.070
# Longitudinal sections. Full breadth of the louvred mould, top of its outer
# roll, keel height, radial distance from shoulder to sill tangent, in metres.
SECTIONS = (
    (FORE, .907,.623,.6128,.012),(-.786,.916,.629,.606,.021),
    (-.691,.879,.627,.611,.032),(-.631,.843,.621,.599,.045),
    (-.541,.796,.608,.531,.061),(-.430,.792,.588,.429,.083),
    (-.274,.820,.551,.355,.097),(-.160,.848,.516,.333,.106),
    ( .035,.883,.466,.289,.111),( .235,.904,.409,.247,.107),
    ( .435,.891,.341,.209,.098),( .610,.861,.275,.174,.081),
    ( .742,.829,.235,.161,.065),( .840,.823,.218,.172,.047),
    ( .946,.810,.233,.204,.027),( AFT,.795,.258,.242,.008),
)
# Lower branch after it separates from the upper rear-wheel housing. The last
# entries turn the laminate back into the floor ahead of the rear tyre.
BRANCH = ((.235,.613,.588),(.358,.616,.548),(.452,.626,.516),
          (.575,.620,.462),(.698,.600,.415),(.812,.603,.378),
          (.895,.654,.339),(.978,.716,.296),(1.032,.758,.275),
          (AFT,.781,.264))
DROP = ((FORE,.001),(-.58,.0012),(-.27,.0012),(-.07,.0016),
        (.065,.004),(.165,.020),(.235,.079),(.32,.115))
# Root station, aft sweep, inboard / outboard termination, throat half-width,
# normal draw. The upper shell overlaps the last two at their installed height.
BLADES = (
    (-.090,.190,.641,.835,.008,.026),(.070,.147,.645,.824,.0085,.025),
    (.226,.128,.656,.817,.009,.024),(.383,.111,.669,.806,.010,.022),
    (.527,.135,.659,.768,.009,.020),(.660,.113,.634,.744,.009,.017),
)
# Cross-section of the deep pocket. Positive draw draws the composite inboard.
DRAW = ((FORE,0.),(.130,0.),(.265,.002),(.428,.031),(.585,.089),
        (.720,.165),(.813,.225),(.910,.190),(AFT,.082))
# Outgoing free edges of the upper rear housing and of the lower air passage.
UPPER_CUT = ((.748,.617,.477),(.809,.642,.443),(.838,.676,.444),(.871,.720,.414),
             (.911,.789,.340),(.948,.853,.266),(.974,.893,.251),
             (1.009,.919,.269),(AFT,.936,.282))
LOWER_CUT = ((.748,.605,.397),(.809,.614,.390),(.849,.623,.353),(.901,.655,.306),
             (.942,.704,.282),(.980,.735,.271),(1.025,.760,.268),
             (AFT,.777,.262))


def _mix(a,b,f):
    return a*(1-f)+b*f


def _clamp(t):
    return min(1.,max(0.,t))


def _ease(a,b,x):
    t=_clamp((x-a)/(b-a))
    return t*t*(3-2*t)


@lru_cache(maxsize=None)
def _slopes(rows):
    """Shape-preserving cubic interpolation between physical section controls."""
    widths=[b[0]-a[0] for a,b in zip(rows,rows[1:])]
    differences=[[(b[k]-a[k])/h for k in range(1,len(a))]
                 for a,b,h in zip(rows,rows[1:],widths)]
    result=[differences[0]]
    for j in range(1,len(rows)-1):
        a,b=widths[j-1:j+1]
        wa,wb=2*b+a,b+2*a
        result.append([(wa+wb)/(wa/i+wb/k) if i*k>0. else 0.
                       for i,k in zip(differences[j-1],differences[j])])
    result.append(differences[-1])
    return result


@lru_cache(maxsize=12000)
def _section(rows,x):
    if x<=rows[0][0]: return rows[0][1:]
    if x>=rows[-1][0]: return rows[-1][1:]
    j=bisect_right([r[0] for r in rows],x)-1
    p,q=rows[j:j+2]; h=q[0]-p[0]; t=(x-p[0])/h; a=1.-t
    d=_slopes(rows)
    return tuple(a*a*(1+2*t)*v+t*t*(1+2*a)*w+
                 h*t*a*(a*d[j][i]-t*d[j+1][i])
                 for i,(v,w) in enumerate(zip(p[1:],q[1:])))


def _plain_row(x):
    return (x,None,'land')


def _stations():
    rows=[_plain_row(x) for x in (FORE,-.752,-.673,-.515,-.396,-.271)]
    for i,blade in enumerate(BLADES):
        c,_,_,_,gap,_=blade
        for x,phase in ((c-.045,'rise'),(c-gap,'lip'),(c,'cap'),(c+gap,'throat'),
                         (c+gap+.044,'recover')):
            rows.append((round(x,6),i,phase))
    rows.extend(_plain_row(x) for x in (.762,.809,.835,.868,.909,.949,.973,1.034,1.055,AFT))
    return tuple(rows)


STATIONS=_stations()
COEDGE_STATIONS=tuple(r[0] for r in STATIONS)


@lru_cache(maxsize=12000)
def _lower(x):
    w,shoulder,keel,roll=_section(SECTIONS,x)
    upper=outer_coedge(x)
    y0=upper.y+(w-upper.y)*.055
    z0=upper.z-_section(DROP,x)[0]
    if x>.160:
        y,z=_section(BRANCH,x); t=_ease(.160,.302,x)
        y0,z0=_mix(y0,y,t),_mix(z0,z,t)
    return y0,z0,w,shoulder,keel,roll


def _deck_z(x,y):
    y0,z0,w,shoulder,_,_=_lower(x)
    t=(y-y0)/max(.001,w-y0)
    # The crossfall grows towards the outer return. The gentle elevated inboard
    # shoulder produces a broad highlight through all of the louvre lands.
    z=_mix(z0,shoulder,.25*t+.43*t*t+.32*t*t*t)
    # A common shallow die draw sinks the whole group of ejectors. A broad
    # spring radius outside it becomes the continuous silver perimeter, while
    # the outer rolled sill retains the full parent section.
    transverse=_clamp((y-.628)/.225)
    front=-.205+.193*transverse**1.70
    length=_ease(front-.044,front+.040,x)*(1.-_ease(.701,.903,x))
    exit_y=_section(((FORE,.846),(-.17,.843),(.12,.849),(.36,.835),(.54,.815),(.76,.758),(AFT,.785)),x)[0]
    wall=_ease(exit_y-.019,exit_y+.010,y)
    across=_ease(y0+.004,y0+.041,y)
    shoulder=wall*(1.-_ease(exit_y+.006,exit_y+.037,y))
    return z+length*(.0045*shoulder-.0275*across*(1.-wall))


def _out_normal(x,y):
    h=.0002
    dx=(_deck_z(min(AFT,x+h),y)-_deck_z(max(FORE,x-h),y))/(min(AFT,x+h)-max(FORE,x-h))
    dy=(_deck_z(x,y+h)-_deck_z(x,y-h))/(2*h)
    return Vector((-dx,-dy,1.)).normalized()


# These are longitudinal event rows for the tool which forms a mouth, not car
# surface guides. Each end turns through a finite tool radius. The outer bridge
# behind a mouth joins the next land on the same laminate.
FAN = ((FORE,0.),(-.405,0.),(-.274,.065),
       *tuple((g[0],g[1]) for g in BLADES),(.811,.094),(.925,.046),(AFT,0.))
WIDTH = ((FORE,.14,.84),(-.37,.14,.84),
         *tuple((g[0],g[2],g[3]) for g in BLADES),(.812,.636,.739),
         (.950,.722,.777),(AFT,.784,.793))
# A station changes its longitudinal rake across the deck, with the inner
# hook and the aft sweep authored in this physical cross section.
RAKE = (0.,.242,.154,.018,.080,.321,.673,.907,1.,1.075,1.093,1.100)
LAND = (0.,0.,.03,.88,1.,.92,.63,.23,.01,0.,0.,0.)
END_RADIUS= (1.,.73,.76,.82,1.,.98,.80,.70,.48,.65,.8,1.)


@lru_cache(maxsize=6)
def _die_axis(i):
    centre,sweep,a,b,_,_=BLADES[i]
    return _out_normal(centre+.46*sweep,.5*(a+b))


def _blade_row(row):
    s,idx,phase=row
    spread=_section(FAN,s)[0]
    raw_inner,raw_outer=_section(WIDTH,s)
    if s<BLADES[0][0]:
        y0,_,w,*_=_lower(s)
        t=_ease(-.350,BLADES[0][0],s)
        raw_inner=_mix(_mix(y0,w,.17),BLADES[0][2],t)
        raw_outer=_mix(_mix(y0,w,.83),BLADES[0][3],t)
    shape=BLADES[idx] if idx is not None else None
    if shape:
        raw_inner,raw_outer=shape[2:4]
        spread=shape[1]
    points=[]
    fspan=(0.,0.,0.,.11,.35,.61,.86,.966,1.,1.,1.,1.)
    for j,rake in enumerate(RAKE):
        x=s+spread*rake
        if phase in ('lip','throat'):
            x+=(s-shape[0])*(END_RADIUS[j]-1.)
        x=max(FORE,min(AFT,x))
        yi,_,w,*_=_lower(x)
        breadth=w-yi
        a=max(yi+.034*breadth,min(w-.22*breadth,raw_inner))
        b=max(a+.09*breadth,min(w-.048*breadth,raw_outer))
        lanes=(yi,_mix(yi,a,.58),a,_mix(a,b,.11),_mix(a,b,.35),
               _mix(a,b,.61),_mix(a,b,.86),_mix(a,b,.966),b,_mix(b,w,.19),_mix(b,w,.57),w)
        y=lanes[j]
        # After the last pressing the narrow prong has straight transverse
        # courses. Let them follow the taper of the lower spring into the floor.
        if s>.714:
            land=(0.,.07,.14,.21,.36,.53,.70,.75,.795,.856,.923,1.)
            y=_mix(y,_mix(yi,w,land[j]),_ease(.714,.809,s))
        if shape and phase in ('lip','cap','throat') and 2<=j<=8:
            # Place the two sides of the throat across its local chord. Each
            # shoulder terminates in a half-round tool end, including a centre
            # control around the end radius; it never closes in an acute V.
            prev,nxt=max(2,j-1),min(8,j+1)
            span=b-a
            axis=Vector((spread*(RAKE[nxt]-RAKE[prev]),span*(fspan[nxt]-fspan[prev]))).normalized()
            cross=Vector((axis.y,-axis.x))
            half=shape[4]*END_RADIUS[j]*(.56+.44*abs(axis.y))
            x=shape[0]+spread*rake
            y=_mix(a,b,fspan[j])
            if phase=='cap':
                if j in (2,8):
                    direction=-1. if j==2 else 1.
                    x+=direction*axis.x*half;y+=direction*axis.y*half
            else:
                direction=-1. if phase=='lip' else 1.
                x+=direction*cross.x*half;y+=direction*cross.y*half
        p=Vector((x,y,_deck_z(x,y)))
        if idx is not None and LAND[j]:
            draw={'rise':.0018,'lip':.0048,'cap':-.35*shape[5],'throat':-shape[5],
                  'recover':-shape[5]*.38}[phase]
            p+=_die_axis(idx)*draw*LAND[j]
        if idx is not None and j<=4:
            radius=(0.,.0009,.0043,.0025,.0006)[j]
            crown={'rise':.03,'lip':.85,'cap':1.,'throat':.95,'recover':.18}[phase]
            p+=_die_axis(idx)*radius*crown
        points.append(p)
    return points


# The inner half of the rising undertray attaches to the forward turning
# vane. Its span narrows into the lower outgoing branch of the rear fork.
PAN = ((FORE,.533,.605),(-.783,.523,.603),(-.690,.512,.594),
       (-.595,.506,.575),(-.420,.504,.446),(-.260,.500,.369),
       (-.055,.498,.316),(.185,.506,.271),(.404,.538,.227),
       (.585,.577,.199),(.740,.598,.181),(.899,.657,.216),
       (1.011,.745,.252),(AFT,.782,.258))


def underside_height(x,y):
    """Installed outer face of the removable sidepod's carbon undertray."""
    _,_,w,z,k,run=_lower(x); inner_y,inner_z=_section(PAN,x)
    deck=k+.10*(z-k)
    v=_clamp((w-run-y)/max(.001,w-run-inner_y))
    bow=.0055*(1.-_ease(-.63,-.37,x))+.0018
    return _mix(deck,inner_z,v)-4.*bow*v*(1.-v)


def _roll(p):
    x=p.x
    _,_,w,z,k,run=_lower(x); iy,iz=_section(PAN,x)
    depth=z-k
    return [Vector((x,w+.041*run,z-.39*depth)),
            Vector((x,w-.33*run,k-.047*depth)),
            Vector((x,w-run,k+.10*depth)),
            Vector((x,iy,iz))]


def _interior(collection,material,sign):
    """Inner surface of the carbon laminate and the upward inboard duct wall.

    From the gills the camera sees the back of the strongly incurved shoulder,
    the floor of the cooling passage, or its inboard wall. The passage itself
    stays open at both ends and discharges into the real fork.
    """
    g=_Cage(sign)
    # The bonded carbon duct starts behind the front-wheel discharge. Its
    # longitudinal stations and transverse radius are shared with the shoulder.
    stations=sorted({_blade_row(r)[-1].x for r in STATIONS
                     if -.402<r[0]<.950 and r[2] not in ('lip','throat','cap')}|{-.392,.973})
    rows=[]
    for x in stations:
        yi,zi,w,z,k,run=_lower(x);py,pz=_section(PAN,x);d=z-k
        taper=1.-_ease(.850,1.010,x)
        gauge=.0035+.0035*taper
        bed=w-run
        mid=_mix(bed,py,.49)
        p=[(w-.18*run,z-.10*d),(w-.035*run-gauge,z-.41*d),
           (w-.37*run-gauge,k+.09*d+gauge),(bed-.003,k+.14*d+gauge),
           (mid,underside_height(x,mid)+1.8*gauge),(py+.008,pz+1.8*gauge),
           (py+.006,pz+1.8*gauge+.018*taper),
           (py+.014*taper,_mix(pz+gauge,zi-.025,.88*taper))]
        rows.append([g.vertex(Vector((x,y,h))) for y,h in p])
    for a,b in zip(rows,rows[1:]):
        for j in range(len(a)-1):g.face((a[j+1],b[j+1],b[j],a[j]))
    side='R' if sign>0 else 'L'
    return g.object(collection,[material],name='Inner carbon duct laminate '+side,levels=1,primary=False)


def _bezier(a,b,c,d,t):
    s=1-t
    return s*s*s*a+3*s*s*t*b+3*s*t*t*c+t*t*t*d


def _web(s,lower):
    u=outer_coedge(s)
    tangent=(u-clamshell(s,.996)).normalized()
    span=(u-lower).length
    # The first strip has exactly the tangent of the physical clamshell at
    # the shared boundary. No false crease is added before the pocket opens.
    simple=[_bezier(u,u+tangent*(span*.28),
                    lower-Vector((0,1.,-.18))*(span*.27),lower,t)
            for t in (0.,.12,.27,.43,.58,.76,1.)]
    if s<=.160: return simple
    t=_ease(.160,.453,s)
    draw=_section(DRAW,s)[0]; height=u.z-lower.z
    handle=min(.028,max(.004,.09*span))
    f=_ease(.200,.697,s)
    free=[u,u+tangent*handle,
          Vector((s-.005*f,u.y+.30*handle-.055*draw,u.z-.22*height)),
          Vector((s+.025*f,_mix(u.y,lower.y,.30)-.18*draw,u.z-.51*height)),
          Vector((s+.047*f,_mix(u.y,lower.y,.53)-.36*draw,u.z-.64*height)),
          Vector((s+.040*f,lower.y-.68*draw,lower.z-.025*height)),lower]
    # The web ends before the rear wheel. Beyond the spring the upper cheek
    # drops sharply into the housing, while the lower ramp has a free edge.
    f=_ease(.712,.831,s)
    if f:
        yu,zu=_section(UPPER_CUT,s); yl,zl=_section(LOWER_CUT,s)
        roof=Vector((s-.003,yu,zu)); sill=Vector((s+.015*(1-_ease(.96,AFT,s)),yl,zl))
        free[2]=free[2].lerp(Vector((s-.008,_mix(u.y,yu,.35),_mix(u.z,zu,.34))),f)
        free[3]=free[3].lerp(roof,f)
        free[5]=free[5].lerp(sill,f)
    # The casting continues into the actual rear-wheel jamb. Its final
    # transverse section is shared with the housing on the other side of the
    # parting plane and the lower branch terminates independently below.
    closing=_ease(.965,AFT,s)
    if closing:
        heel=Vector((s,.936,.282))
        for j,frac in enumerate((0.,.05,.465,1.)):
            q=u.lerp(heel,frac);q.y+=.011*sin(pi*frac)
            free[j]=free[j].lerp(q,closing)
    return [a.lerp(b,t) for a,b in zip(simple,free)]


class _Cage:
    def __init__(self,sign):
        self.sign=sign; self.verts=[]; self.faces=[]; self.material=[]

    def vertex(self,p):
        self.verts.append((p.x,self.sign*p.y,p.z))
        return len(self.verts)-1

    def face(self,ids,material=0):
        self.faces.append(tuple(ids if self.sign>0 else reversed(ids)))
        self.material.append(material)

    def object(self,collection,mats,name=None,levels=2,primary=True):
        side='R' if self.sign>0 else 'L'
        mesh=bpy.data.meshes.new(name or ('Sidepod formed sections '+side))
        # The fork takes out one vertex course at the outlet. Compact the
        # active controls so the editable master contains no loose vertices.
        active=sorted({i for f in self.faces for i in f}); index={v:i for i,v in enumerate(active)}
        self.active=index
        mesh.from_pydata([self.verts[i] for i in active],[],[tuple(index[i] for i in f) for f in self.faces]);mesh.update()
        obj=bpy.data.objects.new(name or ('Sidepod • formed louvres and bifurcated housing '+side),mesh)
        collection.objects.link(obj)
        for m in mats: mesh.materials.append(m)
        for face,mat in zip(mesh.polygons,self.material):
            face.material_index=mat; face.use_smooth=True
        sub=obj.modifiers.new('Catmull-Clark • forming tool','SUBSURF')
        sub.subdivision_type='CATMULL_CLARK';sub.levels=levels;sub.render_levels=levels
        sub.use_limit_surface=True;sub.boundary_smooth='PRESERVE_CORNERS'
        if primary:
            obj['rb17CoachworkCage']=True
            obj['construction']='Continuous quad cage. Six formed apertures, cooling-bay vent and open rear fork.'
        obj['rb17WheelClearance']=True
        return obj


def _make_side(coll,mats,sign,details):
    g=_Cage(sign); points=[]; grid=[]; removed={}; number=len(STATIONS)
    for row in STATIONS:
        s=row[0];deck=_blade_row(row);web=_web(s,deck[0]);cross=web[:-1]+deck+_roll(deck[-1])
        points.append(cross); grid.append([g.vertex(p) for p in cross])
    # Identify apertures topologically. Their borders are shared with the
    # parent shell and turn back into the open cooling passage.
    for i,(s,idx,phase) in enumerate(STATIONS[:-1]):
        if details and phase=='lip':
            removed['louvre '+str(idx)]={(k,j) for k in (i,i+1) for j in range(8,14)}
    if details:
        vent={}
        for i,row in enumerate(STATIONS[:-1]):
            if .538-1e-7<=row[0] and STATIONS[i+1][0]<=.714+1e-7:
                vent[(i,3)]=1
        removed['cooling-bay port']=set(vent)
    removed['fork']={(i,j) for i,r in enumerate(STATIONS[:-1]) if r[0]>=.809 for j in (3,4)}
    absent=set().union(*removed.values())
    for i in range(number-1):
        for j in range(len(grid[0])-1):
            if (i,j) not in absent:
                g.face([grid[i][j],grid[i+1][j],grid[i+1][j+1],grid[i][j+1]],
                       1 if j==len(grid[0])-2 else 0)

    shell=g.object(coll,mats)
    cuts={}
    for name,cells in removed.items():
        if not cells:
            continue
        boundary=set()
        for i,j in cells:
            q=((i,j),(i+1,j),(i+1,j+1),(i,j+1))
            for a,b in zip(q,q[1:]+q[:1]):
                if (b,a) in boundary: boundary.remove((b,a))
                else: boundary.add((a,b))
        vertices={grid[i][j] for edge in boundary for i,j in edge if grid[i][j] in g.active}
        group=shell.vertex_groups.new(name='Tool edge • '+name)
        group.add([g.active[i] for i in vertices],1.0,'REPLACE')
        cuts[group.index]=name
    return shell,_edge_returns(shell,coll,mats,sign,cuts)


def _edge_returns(shell,coll,mats,sign,cuts):
    """Sweep the laminate gauge on the evaluated limit edge of each press tool.

    This is the rounded cut surface of the parent laminate. It shares the
    Catmull-Clark limit edge and avoids applying another subdivision operation
    across the small-radius corner at the end of a louvre.
    """
    dg=bpy.context.evaluated_depsgraph_get();ev=shell.evaluated_get(dg);mesh=ev.to_mesh()
    left={}
    for face in mesh.polygons:
        q=list(face.vertices)
        for a,b in zip(q,q[1:]+q[:1]):
            key=tuple(sorted((a,b)))
            if key in left: del left[key]
            else:left[key]=(a,b)
    labels={v.index:next((k.group for k in v.groups if k.group in cuts and k.weight>.925),None)
            for v in mesh.vertices}
    verts=[];faces=[];material=[]
    for group,name in cuts.items():
        edges=[(a,b) for a,b in left.values() if labels[a]==group and labels[b]==group]
        if not edges:continue
        following=dict(edges);ends=set(following)-set(following.values());closed=not ends
        start=next(iter(ends)) if ends else edges[0][0];path=[start]
        while path[-1] in following and following[path[-1]]!=start:
            path.append(following[path[-1]])
        ps=[mesh.vertices[i].co.copy() for i in path]
        ns=[mesh.vertices[i].normal.copy() for i in path]
        if name.startswith('louvre'):
            axis=_die_axis(int(name.split()[-1])).copy();axis.y*=sign
        elif name=='fork':axis=Vector((0.,sign,-.05)).normalized()
        else:axis=sum(ns,Vector()).normalized()
        ring=[]
        for rim,depth in ((0.,0.),(.00053,.00030),(.00065,.00085),(.00040,.0033)):
            new=[]
            for i,p in enumerate(ps):
                a=ps[(i-1)%len(ps)] if closed or i else p
                b=ps[(i+1)%len(ps)] if closed or i+1<len(ps) else p
                direction=ns[i] if name=='fork' else axis
                inward=(b-a).cross(direction).normalized()
                gauge=.55 if name=='fork' else 1.
                new.append(len(verts));verts.append(p+gauge*(rim*inward-depth*direction))
            if ring:
                for i in range(len(new) if closed else len(new)-1):
                    j=(i+1)%len(new);faces.append((ring[j],ring[i],new[i],new[j]))
                    material.append(0 if depth<=.00085 else 1)
            ring=new
    ev.to_mesh_clear()
    suffix='R' if sign>0 else 'L';m=bpy.data.meshes.new('Formed aperture edge metal and laminate '+suffix)
    m.from_pydata(verts,[],faces);m.update();ob=bpy.data.objects.new('Sidepod aperture laminate returns '+suffix,m);coll.objects.link(ob)
    m.materials.append(mats[0]);m.materials.append(mats[2]);
    for p,i in zip(m.polygons,material):p.use_smooth=True;p.material_index=i
    ob['rb17WheelClearance']=True
    return ob


def build(coll,paint,carbon,lining,detail=True):
    objects=[]
    for sign in (-1,1):
        objects.extend(_make_side(coll,(paint,carbon,lining),sign,detail))
        objects.append(_interior(coll,lining,sign))
    return objects
