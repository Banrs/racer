"""Front lamp tooling and exterior fittings for the 2026 RB17, in metres.

The tooling contour is shared by the shell trim, the lampholder and cover.
The horizontal light guide follows the bonnet return. Its elbow turns into
the six-projector board on the front fender.
"""
from functools import lru_cache
from math import asin, cos, hypot, pi, sin, sqrt

import bpy
from mathutils import Vector

from coachwork_master import nose_edge, normal_at, skin_at


def _smooth(u):
    t = max(0.0, min(1.0, u))
    return t*t*(3.0-2.0*t)


# Tool coordinates run from inboard spear to the aft tip of the lamp.
# The bank is almost fore-and-aft; only the lower section parallels the nose.
_START_Y, _BEND_Y, _BANK_Y, _END_Y = .203, .759, .837, .901
_BROW_GAUGE, _BANK_GAUGE = .0165, .0345


def _guide_offset(y):
    return .026 + .008*_smooth((y-_START_Y)/(_BEND_Y-_START_Y))


@lru_cache(maxsize=1)
def _elbow():
    h = .002
    slope = (nose_edge(_BEND_Y+h).x-nose_edge(_BEND_Y-h).x)/(2*h)
    return nose_edge(_BEND_Y).x+_guide_offset(_BEND_Y), slope


@lru_cache(maxsize=8192)
def _spine(y):
    if y <= _BEND_Y:
        return nose_edge(y).x + _guide_offset(y)
    base, incoming = _elbow()
    radius_span = _BANK_Y-_BEND_Y
    # Integrate a smoothstep change of tangent into the constant bank angle.
    t = min(1.0, (y-_BEND_Y)/radius_span)
    outgoing = 1.94
    transition = radius_span*(incoming*t + (outgoing-incoming)*(t**3-.5*t**4))
    return base + transition + max(0.0, y-_BANK_Y)*outgoing


def _gauge(y):
    # The inner tip has a long dart. The projector end has a short round cap.
    lead = min(1.0, max(0.0, (y-_START_Y)/.050))
    tip = min(1.0, max(0.0, (_END_Y-y)/.011))
    g = _BROW_GAUGE + (_BANK_GAUGE-_BROW_GAUGE)*_smooth((y-.752)/.086)
    return g*(1-(1-lead)**2.6)*sqrt(max(0.,1-(1-tip)**2))


@lru_cache(maxsize=8192)
def _lamp_section(y):
    d = .0007
    slope = (_spine(y+d)-_spine(y-d))/(2*d)
    length = hypot(1., slope)
    return _spine(y), y, .5*_gauge(y)/length, -.5*_gauge(y)*slope/length


@lru_cache(maxsize=1)
def _brow_tool():
    # The straight optical cassette sits on a rolled seat. Its face has a
    # 43-degree included view above the track in frontal section. As the
    # fender already reaches that slope, the forming depth runs out.
    from cockpit_package import interpolation
    rows = []
    ys = sorted(set([_START_Y,.253,.748,.805] +
                    [_START_Y+(.805-_START_Y)*i/40 for i in range(41)]))
    for y in ys:
        cx = _spine(y)
        slope = (_spine(y+.0007)-_spine(y-.0007))/.0014
        width = .5*_gauge(y)*hypot(1.,slope)
        native_rise = skin_at(cx+width,y).z-skin_at(cx-width,y).z
        # Form the inclination about the nominal cassette centre. Its
        # installation datum at the inner nose is resolved below.
        half_rise = .5*max(0.,.935*_gauge(y)-native_rise)
        half_rise *= 1.-_smooth((y-.716)/.089)
        rows.append((y,cx,width,half_rise))
    return interpolation(rows)


@lru_cache(maxsize=32768)
def lamp_brow_offset(x,y):
    """Pressed upper-mould Z offset, shared by the paint and lamp in metres."""
    y = abs(y)
    if y<=_START_Y or y>=.805 or x<-2.49 or x>-2.035:
        return 0.
    cx,w,height = _brow_tool()(y)
    if height<1.e-8 or w<1.e-8:
        return 0.
    d = x-cx
    q = abs(d)/w
    # At the inboard tip the fore coaming is nearly level. Lift the seat
    # datum there so its forward seal clears the painted nose in elevation.
    lift = .78*(1.-_smooth((y-.35)/.15))
    if q<=1.:
        return height*(d/w+lift)
    # The aft shoulder is drawn over a longer flange. In front the roll
    # dies entirely before the external bonnet edge.
    feather = .031 if d>0. else min(.022,max(.004,cx-nose_edge(y).x-w-.002))
    t = (abs(d)-w)/feather
    if t>=1.:return 0.
    fifth = t*t*t*(10.+t*(-15.+6.*t))
    return height*((1. if d>0. else -1.)+lift)*(1.-fifth)


def _tool_point(y, across):
    x, y, nx, ny = _lamp_section(y)
    return (x+across*nx, y+across*ny)


# Short spans at the two tips preserve the actual cusp and rounded end even
# when the lower shell uses a relatively coarse longitudinal tessellation.
_GUIDE_KNOTS = tuple(sorted(set(
    [_START_Y, _END_Y] +
    [_START_Y + .050*(i/9)**2 for i in range(1,10)] +
    [.253 + (.748-.253)*i/24 for i in range(1,25)] +
    [.748 + (.889-.748)*i/27 for i in range(1,28)] +
    [_END_Y-.012*(i/9)**2 for i in range(1,10)]
)))


@lru_cache(maxsize=1)
def lamp_outline():
    """One closed tool in physical (X aft, positive Y outboard), no repeat."""
    return tuple([_tool_point(y, 1.) for y in _GUIDE_KNOTS]
                 + [_tool_point(y, -1.) for y in _GUIDE_KNOTS[-2:0:-1]])


def lamp_limits():
    """First and last physical X of the tool."""
    xs = [p[0] for p in lamp_outline()]
    return min(xs), max(xs)


def lamp_stations():
    return tuple(sorted({p[0] for p in lamp_outline()}))


def _tool_slice(value, axis):
    pts = lamp_outline()
    hits = []
    for a,b in zip(pts, (*pts[1:],pts[0])):
        lo,hi = a[axis], b[axis]
        if min(lo,hi)-1.e-9<=value<=max(lo,hi)+1.e-9:
            t = (value-lo)/(hi-lo) if abs(hi-lo)>1.e-10 else 0.
            hits.append(a[1-axis]+t*(b[1-axis]-a[1-axis]))
    return (min(hits),max(hits)) if hits else None


def lamp_cut(x):
    """Lateral limits at physical X, or None outside the tool."""
    return _tool_slice(x,0)


def lamp_cut_across(y):
    """Longitudinal limits at positive lateral Y."""
    return _tool_slice(y,1)


class _Part:
    """Mesh construction with shared section boundaries and identical tip poles."""
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.materials = []
        self.indices = []
        self.smooth = []
        self.by_position = {}

    def vertex(self, p):
        key = tuple(round(v, 8) for v in p)
        if key not in self.by_position:
            self.by_position[key] = len(self.vertices)
            self.vertices.append(tuple(p))
        return self.by_position[key]

    def face(self, points, mat, smooth=True):
        ids = tuple(dict.fromkeys(self.vertex(p) for p in points))
        if len(ids) < 3:
            return
        if mat not in self.materials:
            self.materials.append(mat)
        self.faces.append(ids)
        self.indices.append(self.materials.index(mat))
        self.smooth.append(smooth)

    def between(self, outer, inner, mat, closed=True, smooth=True):
        n = len(outer)
        for i in range(n if closed else n-1):
            j = (i+1)%n
            self.face((outer[i],outer[j],inner[j],inner[i]), mat,smooth)

    def object(self, coll, name, pair=True, subd=0):
        data = bpy.data.meshes.new(name)
        data.from_pydata(self.vertices, [], self.faces)
        for mat in self.materials:
            data.materials.append(mat)
        for f,mi,smooth in zip(data.polygons,self.indices,self.smooth):
            f.material_index, f.use_smooth = mi,smooth
        data.update()
        obj = bpy.data.objects.new(name + (' • R' if pair else ''), data)
        coll.objects.link(obj)
        if subd:
            mod = obj.modifiers.new('Formed mould • Catmull-Clark', 'SUBSURF')
            mod.levels = mod.render_levels = subd
        obj['rb17Role'] = 'body'
        if pair:
            other = obj.copy()
            other.name = name + ' • L'
            other.scale.y = -1.
            coll.objects.link(other)
        return obj


def _material(name, zone, color, metal=0., rough=.24, coat=0., light=0.,
              transmission=0., alpha=1., ior=1.5):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color,alpha)
    m.use_nodes = True
    bs = m.node_tree.nodes.get('Principled BSDF')
    for key,val in [('Base Color',(*color,1.)),('Metallic',metal),('Roughness',rough),
                    ('Coat Weight',coat),('Coat Roughness',max(.045,rough*.65)),
                    ('Emission Color',(*color,1.)),('Emission Strength',light),
                    ('Transmission Weight',transmission),('Alpha',alpha),('IOR',ior)]:
        bs.inputs[key].default_value = val
    if alpha<1 and hasattr(m,'surface_render_method'):
        m.surface_render_method = 'DITHERED'
    m.use_backface_culling = False
    m['rb17Zone'] = zone
    return m


@lru_cache(maxsize=18000)
def _mould(x,y):
    return skin_at(x,y), normal_at(x,y)


def _at(x,y,d):
    p,n = _mould(x,y)
    return p+n*d


@lru_cache(maxsize=12000)
def _lamp_mould(x,y):
    p,n = _mould(x,y)
    h = lamp_brow_offset(x,y)
    if abs(h)<1.e-9 and (y<.201 or y>.805):
        return p,n
    delta = .00016
    dx = (lamp_brow_offset(x+delta,y)-lamp_brow_offset(x-delta,y))/(2*delta)
    dy = (lamp_brow_offset(x,y+delta)-lamp_brow_offset(x,y-delta))/(2*delta)
    formed = Vector((p.x,p.y,p.z+h))
    normal = Vector((n.x-n.z*dx,n.y-n.z*dy,n.z)).normalized()
    return formed,normal


def _lamp_xy(y,u,scale=1.,start_in=0.,end_in=0.):
    t = (y-_START_Y)/(_END_Y-_START_Y)
    yy = y + (1-t)*start_in-t*end_in
    x,_,nx,ny = _lamp_section(yy)
    if yy != y:
        g = _gauge(yy)
        ratio = _gauge(y)/g if g>1.e-9 else 0.
        nx *= ratio
        ny *= ratio
    return x+u*scale*nx, yy+u*scale*ny


def _lamp_point(y,u,scale=1.,start_in=0.,end_in=0.,height=0.):
    p,n = _lamp_mould(*_lamp_xy(y,u,scale,start_in,end_in))
    return p+n*height


def _lamp_ring(scale, a, b, height):
    def p(y,u):
        return _lamp_point(y,u,scale,a,b,height(y) if callable(height) else height)
    return ([p(y,1.) for y in _GUIDE_KNOTS]
            + [p(y,-1.) for y in _GUIDE_KNOTS[-2:0:-1]])


def _lamp_tray(coll, black, gasket, anodized):
    p = _Part()
    stages = [(1.,0.,0.,0.),
              (.97,.0007,.0002,-.0003),
              (.88,.0017,.0006,-.00065),
              (.85,.0022,.0008,-.0021),
              (.80,.0029,.0011,lambda y:-.0077-.009*_smooth((y-.745)/.080))]
    rings = [_lamp_ring(*stage) for stage in stages]
    for a,b,mat in zip(rings,rings[1:],(anodized,anodized,gasket,black)):
        p.between(a,b,mat)
    scale,a,b,z = stages[-1]
    floor = [[_lamp_point(y,u,scale,a,b,z(y)) for u in (-1.,1.)]
             for y in _GUIDE_KNOTS]
    for r,s in zip(floor,floor[1:]):
        p.between(r,s,black,closed=False)
    p.object(coll,'Headlamp • drawn socket and nickel seal land')


def _lamp_cover(coll, cover):
    p = _Part()
    # Uniformly moulded optical polycarbonate, curved in both axes. The
    # outer air interface sits just inside the perimeter of the rubber seal.
    def section(y, lower):
        u_tip = _smooth((y-_START_Y)/.022)*_smooth((_END_Y-y)/.006)
        return [_lamp_point(y,u,.884,.00165,.00059,
                            -.00049 + u_tip*(1-u*u)*.00055
                            - (.00095 if lower else 0.))
                for u in ((-1.,0.,1.) if lower else (-1.,-.55,0.,.55,1.))]
    top = [section(y,False) for y in _GUIDE_KNOTS]
    back = [section(y,True) for y in _GUIDE_KNOTS]
    for i in range(len(top)-1):
        p.between(top[i],top[i+1],cover,False)
        p.between(back[i+1],back[i],cover,False)
        for j,k in ((0,1),(-1,-1)):
            if k>0:
                verts = (top[i][j],top[i+1][j],back[i+1][j],back[i][j])
            else:
                verts = (top[i+1][j],top[i][j],back[i][j],back[i+1][j])
            p.face(verts,cover)
    p.object(coll,'Headlamp • single convex hard-coated cover')


def _lightguide(coll, base, guide, phosphor):
    p = _Part()
    knots = [y for i,y in enumerate(_GUIDE_KNOTS) if .215<y<.784
             and (y<.253 or y>.735 or i%2==0)] + [.213,.782,.790,.795,.800]
    rows = []
    for y in sorted(set(knots)):
        edge = _smooth((y-.213)/.034)*_smooth((.800-y)/.026)
        half = .54*edge
        # A forward-emitting prism with a polished upper face and an
        # aluminised return. Its luminous surface faces the track ahead.
        profile = ((-.82,-.00445),(-1.,-.00295),(-.82,-.00172),(-.46,-.00128),
                   (.34,-.00125),(.84,-.00158),(1.,-.00255),(.86,-.00505),
                   (-.68,-.00505))
        row = [_lamp_point(y,u*half-.115*edge,height=-.0038+(z+.0038)*edge)
               for u,z in profile]
        rows.append(row)
    for a,b in zip(rows,rows[1:]):
        for j,mat in enumerate((base,phosphor,phosphor,guide,guide,guide,base,base,base)):
            k = (j+1)%len(a)
            p.face((a[j],a[k],b[k],b[j]),mat)
    p.object(coll,'DRL • optical wedge and forward luminous face')


def _superellipse(t, power_x=.65, power_y=.65):
    c,s = cos(t),sin(t)
    return (abs(c)**power_x * (1. if c>=0. else -1.),
            abs(s)**power_y * (1. if s>=0. else -1.))


def _pupil_centres():
    # Six equal pitches measured on the actual developed face of the board.
    lo,hi = .805,.897
    ys = [lo+(hi-lo)*i/48 for i in range(49)]
    centres = [skin_at(_spine(y),y) for y in ys]
    run = [0.]
    for a,b in zip(centres,centres[1:]):
        run.append(run[-1]+(b-a).length)
    pitch = run[-1]/6
    out = []
    for i in range(6):
        target = (i+.5)*pitch
        k = next(k for k in range(1,len(run)) if run[k]>=target)
        f = (target-run[k-1])/(run[k]-run[k-1])
        out.append(ys[k-1]+f*(ys[k]-ys[k-1]))
    return out,pitch


def _projectors(coll, black, metal, ceramic, led, lens):
    p = _Part()
    ys,pitch = _pupil_centres()
    for y in ys:
        surf,n = _mould(_spine(y),y)
        delta = .001
        along = (skin_at(_spine(y+delta),y+delta)-
                 skin_at(_spine(y-delta),y-delta)).normalized()
        across = along.cross(n).normalized()
        # The board is canted on the fender. Its reflector facets turn the
        # individual optical axes forward underneath the common cover.
        front = Vector((-1.,0.,.085))
        optical = (n*.62+front*.38).normalized()
        wide = (across-optical*across.dot(optical)).normalized()
        rise = optical.cross(wide).normalized()
        # Section width is physical on the curved mould, not a projected
        # dimension in plan.
        section = (_lamp_point(y,1.)-_lamp_point(y,-1.)).length
        w,h = .349*section,.439*pitch
        origin = surf-n*.0064
        def ring(rx,ry,depth,tilt=0.,offset=0.,power=.53):
            U = across.lerp(wide,tilt).normalized()
            V = along.lerp(rise,tilt).normalized()
            N = n.lerp(optical,tilt).normalized()
            points = []
            for i in range(16):
                a,b = _superellipse(2*pi*i/16,power,power+.02)
                # The actual optical cells are rounded lozenges with a
                # small sheared reflector facet on their trailing edge.
                points.append(origin+U*((a*(1+.065*b)+.19*b)*w*rx+offset*w)+
                              V*(b*h*ry)+N*depth)
            return points

        # An open polished reflector cavity is machined into each carrier.
        # Its non-coplanar shoulders catch different strips of the studio.
        rim0 = ring(1.,1.,-.0037)
        rim1 = ring(1.,1.,-.00085)
        rim2 = ring(.92,.93,0.)
        rim3 = ring(.81,.82,-.00015)
        throat = ring(.62,.68,-.0051,.84,.15,.43)
        bottom = ring(.58,.62,-.0058,.95,.15,.40)
        for a,b,mat,smooth in [(rim0,rim1,black,True),(rim1,rim2,black,True),
                               (rim2,rim3,metal,True),(rim3,throat,metal,False),
                               (throat,bottom,ceramic,True)]:
            p.between(a,b,mat,smooth=smooth)

        # Phosphor tile and its raised freeform TIR optic are distinct from
        # the specular collector and have genuine optical relief.
        emitter = ring(.55,.58,-.0051,.95,.15,.35)
        p.between(bottom,emitter,ceramic)
        p.face(emitter,led,False)
        # Closed die-cast carrier and the rear face of the clear moulding
        # keep both optical media physically bounded.
        back = ring(.73,.72,-.0101)
        p.between(back,rim0,black)
        p.face(list(reversed(back)),black)
        collar = ring(.647,.700,-.0040,.77,.155,.38)
        waist = ring(.633,.682,-.0010,.69,.152,.39)
        shoulder = ring(.595,.642,-.0003,.67,.150,.42)
        crown = ring(.525,.583,.00004,.64,.149,.43)
        centre = origin+n*.00015+wide*(w*.149)
        p.face(list(reversed(collar)),lens)
        for a,b in ((collar,waist),(waist,shoulder),(shoulder,crown)):
            p.between(a,b,lens)
        for i,a in enumerate(crown):
            p.face((a,crown[(i+1)%len(crown)],centre),lens)
    p.object(coll,'Six beam projectors • reflectors, dies and TIR optics')


def _bezier2(p0,p1,p2,p3,t):
    q = 1.-t
    return tuple(q**3*a+3*q*q*t*b+3*q*t*t*c+t**3*d
                 for a,b,c,d in zip(p0,p1,p2,p3))


SERVICE_SPAN_SAMPLES=(18,37,9)


@lru_cache(maxsize=1)
def service_centreline():
    """Physical removable front panel, including its return into the cowl."""
    from cockpit_package import canopy_join
    end = -1.335
    toe = (-2.292,0.)
    corner = (-2.220,.120)
    shoulder = (-1.405,.276)
    coedge = (end,canopy_join(end)[0]-.0007)
    spans = ((toe,(-2.292,.087),(-2.292,.107),corner),
             (corner,(-1.890,.169),(-1.611,.192),shoulder),
             (shoulder,(-1.375,.266),(-1.352,.250),coedge))
    out = [toe]
    for (a,b,c,d),n in zip(spans,SERVICE_SPAN_SAMPLES):
        out.extend(_bezier2(a,b,c,d,i/n) for i in range(1,n+1))
    return tuple(out)


def _service_loop_edges(half_gap=.00083):
    spine = service_centreline()
    a,b = [],[]
    for i,(x,y) in enumerate(spine):
        lo,hi = spine[max(0,i-1)],spine[min(len(spine)-1,i+1)]
        dx,dy = hi[0]-lo[0],hi[1]-lo[1]
        mag = hypot(dx,dy)
        nx,ny = half_gap*dy/mag,-half_gap*dx/mag
        if i==0: nx,ny = half_gap,0.
        a.append((x+nx,max(0.,y+ny)))
        b.append((x-nx,max(0.,y-ny)))
    return a,b


@lru_cache(maxsize=1)
def service_outline():
    """1.66 mm parting slot. The first section meets the centre parting plane."""
    a,b = _service_loop_edges()
    return tuple(a+list(reversed(b)))


def service_panel_outline():
    """Positive-half removable skin perimeter, useful to name the cut panel."""
    from cockpit_package import canopy_join, PLINTH_TIP
    spine = service_centreline()
    x_end = spine[-1][0]
    inner = []
    for i in range(1,33):
        x = x_end+(PLINTH_TIP-x_end)*i/32
        inner.append((x,canopy_join(x)[0]))
    return tuple(list(spine)+inner)


# A single transverse-section net forms the mounting shoe, stalk and head.
# Each station specifies lateral offset, rise, section radius, nose and tail
# reach. The rear face is tooled on an oblique plane towards the driver.
_MIRROR_SECTIONS = (
    (0., .004,.0103,.032,.033),(.0004,.014,.0090,.032,.032),
    (.004,.043,.0069,.033,.030),(.013,.088,.0064,.034,.029),
    (.025,.117,.0081,.035,.028),(.041,.132,.0130,.036,.027),
    (.062,.135,.0225,.036,.025),(.101,.138,.0280,.035,.023),
    (.146,.139,.0290,.033,.021),(.178,.139,.0253,.031,.018),
    (.201,.138,.0170,.023,.011),(.209,.137,.0082,.011,.005),
    (.2097,.137,0.,0.,0.),
)


@lru_cache(maxsize=4096)
def _mirror_section(t):
    # Open-uniform cubic B-spline; consecutive sections share three poles.
    poles = _MIRROR_SECTIONS
    n = len(poles)
    spans = n-3
    q = max(0.,min(1.,t))*spans
    j = min(n-1,int(q)+3)
    vals = [list(poles[i]) for i in range(j-3,j+1)]
    def knot(i):
        return max(0,min(i-3,spans))
    for r in range(1,4):
        for k in range(3,r-1,-1):
            i = j-3+k
            a,b = knot(i),knot(i+4-r)
            h = (q-a)/(b-a) if b>a else 0.
            vals[k] = [u*(1-h)+v*h for u,v in zip(vals[k-1],vals[k])]
    return vals[3]


def _mirror_parameter(outboard):
    lo,hi = 0.,1.
    for _ in range(24):
        t = (lo+hi)*.5
        if _mirror_section(t)[0]<outboard:
            lo = t
        else:
            hi = t
    return (lo+hi)*.5


def _mirror(coll, paint, backing, silver, glass):
    p = _Part()
    heel_x,heel_y = -.881,.8025
    base = skin_at(heel_x,heel_y)
    n_glass = Vector((1.,-.43,-.12)).normalized()
    def glass_plane(y,z):
        return -.841+.43*(y-.851)+.12*(z-.774)
    def shoe(a,scale,lift):
        x = heel_x+scale*.0465*cos(a)
        y = heel_y+scale*(.0158*sin(a)+.0056*cos(a))
        return _at(x,y,lift)
    def stock(t,a):
        lat,z,r,nose,tail = _mirror_section(t)
        ahead = _mirror_section(min(1.,t+.00025))
        behind = _mirror_section(max(0.,t-.00025))
        dy,dz = ahead[0]-behind[0],ahead[1]-behind[1]
        length = hypot(dy,dz)
        y = base.y+lat+r*sin(a)*dz/length
        h = base.z+z-r*sin(a)*dy/length
        c = cos(a)
        center = heel_x + .012*_smooth(lat/.045)
        stem = center+c*((nose+tail)*.5+(tail-nose)*.5*c)
        # The first two fifths of the aft section are a planar glass seat.
        f = max(0.,(.58-c)/1.58)
        head = glass_plane(y,h)-(nose+tail)*f**1.32
        blend = _smooth((lat-.021)/.038)
        return Vector((stem*(1-blend)+head*blend,y,h))
    def skin(t,a):
        v = stock(t,a)
        if t<.20:
            v += (shoe(a,.70,.0037)-stock(0.,a))*(1-_smooth(t/.20))
        return v

    ya,yb = .052,.202
    lo,hi = _mirror_parameter(ya),_mirror_parameter(yb)
    # Cosine spacing resolves both ends of the physical glass aperture
    # without a pole running through the visible face of the head.
    bank = [_mirror_parameter(ya+(yb-ya)*(.5-.5*cos(pi*i/10)))
            for i in range(11)]
    ts = sorted(set([0.,.090,.185,.277,lo,hi,1.]
                    +bank+[hi+(1-hi)*f for f in (.46,.81)]))
    angular = 13
    def alpha(t):
        y,_,r,_,_ = _mirror_section(t)
        if t<=lo+1.e-7 or t>=hi-1.e-7:return 0.
        q = (y-ya)/(yb-ya)
        return asin(min(.98,.0230*2*sqrt(max(0.,q*(1-q)))/r))
    rows = []
    for t in ts:
        g = alpha(t)
        rows.append([skin(t,g+(2*pi-2*g)*j/angular) for j in range(angular+1)])
    for a,b in zip(rows,rows[1:]):
        p.between(a,b,paint,closed=False)
    last = None
    for size,lift in ((1.0,-.00035),(.985,.00012),(.925,.00135),(.80,.00295)):
        row = [shoe(2*pi*i/angular,size,lift) for i in range(angular+1)]
        if last:p.between(last,row,paint,closed=False)
        last = row
    p.between(last,rows[0],paint,closed=False)
    # Closing this hidden flange also keeps the editable SubD shell watertight.
    p.face(list(reversed([shoe(2*pi*i/angular,1.,-.00035)
                          for i in range(angular)])),backing)

    rim_rows = [r for t,r in zip(ts,rows) if lo-1.e-7<=t<=hi+1.e-7]
    rim = [r[0] for r in rim_rows]+[r[-1] for r in rim_rows[-2:0:-1]]
    mid = sum(rim,Vector((0.,0.,0.)))/len(rim)
    def inset(scale,depth):
        return [mid+(v-mid)*scale-n_glass*depth for v in rim]
    # Three actual return sections and a silvered, gently convex insert
    # turn the mirror into one closed multi-material assembly.
    r1,r2,r3,r4 = (inset(.983,.00015),inset(.963,.0015),
                   inset(.944,.0033),inset(.930,.00345))
    for a,b,mat in ((rim,r1,paint),(r1,r2,backing),(r2,r3,silver),(r3,r4,glass)):
        p.between(a,b,mat)
    n = len(rim_rows)
    spans = []
    for j in range(n):
        low = r4[j]
        if j in (0,n-1):
            spans.append([low]*5)
            continue
        high = r4[-j]
        k = sin(pi*j/(n-1))
        spans.append([low.lerp(high,u)+n_glass*(.0008*k*(1-(2*u-1)**2))
                      for u in (0.,.27,.5,.73,1.)])
    for a,b in zip(spans,spans[1:]):
        p.between(b,a,glass,closed=False)
    p.object(coll,'Mirror • swan neck and recessed silvered glass',subd=1)


def _fasteners(coll, metal, black):
    from cockpit_package import canopy_join
    p = _Part()
    x = -1.092
    y = canopy_join(x)[0]+.012
    center,n = _mould(x,y)
    axis = Vector((0.,1.,0.))
    u = (axis-n*axis.dot(n)).normalized()
    v = n.cross(u).normalized()
    def ring(radius,z,drive=False):
        row = []
        for i in range(18):
            t = 2*pi*i/18
            # Broached six-lobe drive is recessed into the head itself.
            r = radius*(1.+.15*cos(6*t)) if drive else radius
            row.append(center+u*(r*cos(t))+v*(r*sin(t))+n*z)
        return row
    stages = ((.00425,-.00010,False),(.00425,.00038,False),
              (.0037,.00054,False),(.00315,.00051,False),(.00305,.00087,False),
              (.00155,.00091,True),(.00132,.00072,True),(.00124,.00010,True))
    rings = [ring(*s) for s in stages]
    for a,b,mat in zip(rings,rings[1:],(black,metal,black,metal,metal,metal,black)):
        p.between(a,b,mat)
    p.face(rings[-1],black,False)
    p.face(list(reversed(rings[0])),black)
    p.object(coll,'Scuttle • captive flush six-lobe panel fastener')


# Charging-bull silhouette, reduced from the Red Bull mark in Simple Icons
# v14.0.0. At badge scale the narrowest printable detail is about 0.12 mm.
# https://github.com/simple-icons/simple-icons/blob/14.0.0/icons/redbull.svg
_BULL = (
    (13,115),(13,121),(20,130),(35,134),(34,138),(17,154),(16,170),(20,177),
    (29,183),(48,182),(54,207),(48,212),(37,214),(32,226),(13,241),(11,249),
    (21,250),(31,240),(42,240),(53,232),(73,233),(86,227),(93,216),(92,211),
    (79,224),(48,228),(35,236),(36,231),(44,224),(81,215),(89,204),(93,186),
    (96,188),(94,199),(98,208),(134,209),(138,207),(138,201),(141,200),
    (146,210),(161,222),(162,230),(154,236),(146,235),(136,223),(124,225),
    (128,233),(135,235),(144,245),(175,237),(181,232),(185,223),(177,207),
    (170,206),(178,221),(178,226),(172,233),(173,222),(164,206),(165,203),
    (175,200),(181,183),(184,185),(180,203),(201,201),(190,218),(194,220),
    (192,231),(195,234),(226,229),(232,224),(246,233),(255,234),(243,224),
    (237,208),(253,225),(262,226),(253,220),(241,202),(234,170),(229,159),
    (208,135),(183,116),(167,116),(134,131),(123,140),(107,143),(94,154),
    (71,159),(44,176),(31,177),(24,171),(22,160),(25,154),(41,140),
    (45,131),(44,127),(36,121),(15,113),
)


def _badge(coll, silver, etch):
    from mathutils import Matrix
    from mathutils.geometry import tessellate_polygon
    part = _Part()
    from nose_section import UPPER_TO_TIP
    x = nose_edge(0.).x-UPPER_TO_TIP+.0388
    center = skin_at(x,0.)
    u = Vector((0.,-1.,0.))
    v = (skin_at(x+.0015,0.)-skin_at(x-.0015,0.)).normalized()
    n = u.cross(v).normalized()
    r = .0184
    def place(a,b,z):
        return center+u*a+v*b+n*z
    def ring(rad,z):
        return [place(rad*cos(2*pi*i/40),rad*sin(2*pi*i/40),z) for i in range(40)]
    rows = [ring(r*a,z) for a,z in ((1.,.00008),(1.,.00024),(.965,.00040),
                                      (.931,.00043),(.906,.00033),(.867,.00032))]
    for a,b,mat in zip(rows,rows[1:],(silver,silver,silver,etch,silver)):
        part.between(a,b,mat)
    for i,pt in enumerate(rows[-1]):
        part.face((pt,rows[-1][(i+1)%len(rows[-1])],center+n*.00032),silver)
    # The two halves of the stamped crest face one another. The marking is
    # fully modelled foil on a separately formed, turned aluminium substrate.
    for hand in (1.,-1.):
        pts = [Vector((hand*((a-264)/264)*r*.872,(175-b)/143*r*.64-.0034,0.))
               for a,b in _BULL]
        indices = tessellate_polygon([pts])
        for tri in indices:
            q = [pts[i] for i in tri]
            if (q[1]-q[0]).cross(q[2]-q[0]).z<0:q.reverse()
            part.face([place(p.x,p.y,.000367) for p in q],etch)
    part.object(coll,'Nose crest • turned medallion and opposing stamped bulls',pair=False)
    font = bpy.data.curves.new('Red Bull • foil wordmark','FONT')
    font.body = 'Red Bull'
    font.align_x = 'CENTER'
    font.align_y = 'CENTER'
    font.size = .0067
    font.space_character = .97
    font.resolution_u = 3
    font.fill_mode = 'BOTH'
    font.materials.append(etch)
    text = bpy.data.objects.new('Nose crest • upper foil wordmark',font)
    coll.objects.link(text)
    text['rb17Role'] = 'body'
    frame = Matrix((u,v,n)).transposed().to_4x4()
    frame.translation = place(0.,.0072,.000374)
    text.matrix_world = frame


def build(coll, paint, carbon, lining, detail=True):
    """Populate the master collection after trimming lamp and service tools."""
    if not detail:
        return
    seal = _material('Headlamp • graphite compression gasket','CARBON',
                     (.019,.024,.031),.16,.28)
    black = _material('Optics • black anodised reflector bed','CARBON',
                      (.008,.012,.017),.42,.23,.20)
    silver = _material('Optics • vacuum-aluminised reflector facets','METAL',
                       (.80,.84,.89),.98,.092,.12)
    rim = _material('Optics • dark nickel seal land','METAL',
                    (.052,.065,.080),.78,.19)
    ceramic = _material('Headlight • ceramic carrier','CARBON',
                        (.27,.30,.34),.15,.25)
    led = _material('Headlight • white ceramic phosphor','HEADLIGHT',
                    (.98,.985,1.0),.025,.25,light=2.5)
    opal = _material('Daylight • polished milky light guide','HEADLIGHT',
                     (.78,.83,.88),.15,.18,.27,.68,.12,.90,1.48)
    cover = _material('Headlight • clear hard-coated polycarbonate','GLASS',
                      (.94,.97,1.0),.0,.067,.12,0.,.96,.38,1.51)
    pupil = _material('Headlight • clear TIR collector optic','GLASS',
                      (.95,.97,1.),.0,.056,.05,0.,.96,.40,1.49)
    mirror = _material('Rear-view mirror • vacuum-silvered glass','METAL',
                       (.82,.87,.94),1.,.052,.26)
    emblem = _material('Nose crest • satin aluminium','METAL',
                       (.52,.57,.64),.89,.26)
    etched = _material('Nose crest • graphite laser etch','METAL',
                       (.28,.31,.35),.78,.29)
    _lamp_tray(coll,black,seal,rim)
    _lamp_cover(coll,cover)
    _lightguide(coll,silver,opal,led)
    _projectors(coll,black,silver,ceramic,led,pupil)
    _mirror(coll,paint,seal,silver,mirror)
    _fasteners(coll,rim,black)
    _badge(coll,emblem,etched)
