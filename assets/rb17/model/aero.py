"""Wing, floor and diffuser tooling for the final-design RB17.

Dimensions are metres. X increases aft, Y across the car and Z upwards.
The source comprises finite-thickness, editable Catmull-Clark mouldings.
Cross sections define actual leading edges, chord lengths, tunnel throats
and component joints. No image projection is used for the construction.
"""
from bisect import bisect_right
from math import pi, sin, cos
import bmesh
import bpy
import numpy as np
from mathutils import Vector

from sidepod import underside_height
from forebody_stations import installed_point
from package import FRONT_AXLE, FRONT_RADIUS


def _twill_maps():
    """Two-over-two twill with individual filaments and a shallow embossed normal."""
    names = ("RB17 | Aero twill albedo", "RB17 | Aero twill normal")
    if all(bpy.data.images.get(name) for name in names):
        return tuple(bpy.data.images[name] for name in names)
    n = 512
    v, u = np.mgrid[0:n, 0:n] / n
    a, b = (u + v) * 12, (v - u) * 12
    cross = (np.floor(a) - np.floor(b)) % 4 < 2
    across = np.where(cross, a, b)
    along = np.where(cross, b, a)
    crown = np.sin(np.pi * (across % 1)) ** .62
    filament = np.cos(2 * np.pi * (across * 6 + .030 * np.sin(along * np.pi)))
    plain = (.084 + .024 * cross + .023 * crown + .006 * filament * crown)
    rgba = np.ones((n, n, 4), dtype=np.float32)
    for i, channel in enumerate((.94, .975, 1.0)):
        rgba[:, :, i] = plain * channel
    height = .73 * crown + .036 * filament + .10 * cross
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * .39
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * .39
    norm = np.sqrt(1 + dx*dx + dy*dy)
    normal = np.ones_like(rgba)
    normal[:, :, 0] = .5 - .5 * dx / norm
    normal[:, :, 1] = .5 - .5 * dy / norm
    normal[:, :, 2] = .5 + .5 / norm
    result = []
    for name, pixels, space in zip(names, (rgba, normal), ("sRGB", "Non-Color")):
        img = bpy.data.images.new(name, n, n, alpha=False)
        img.colorspace_settings.name = space
        img.pixels.foreach_set(pixels.ravel())
        img.file_format = 'PNG'
        img.update()
        img.pack()
        result.append(img)
    return tuple(result)


def _material(name, rgb, rough, metal, coat=0, emission=0, textured=False):
    name = "RB17 | " + name
    old = bpy.data.materials.get(name)
    if old:
        return old
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1.0)
    mat.use_nodes = True
    mat.use_backface_culling = True
    tree = mat.node_tree
    bs = tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*rgb, 1.0)
    bs.inputs['Metallic'].default_value = metal
    bs.inputs['Roughness'].default_value = rough
    bs.inputs['Coat Weight'].default_value = coat
    bs.inputs['Coat Roughness'].default_value = rough * .58
    if emission:
        bs.inputs['Emission Color'].default_value = (*rgb, 1.0)
        bs.inputs['Emission Strength'].default_value = emission
    if 'carbon' in name.lower():
        bs.inputs['IOR'].default_value = 1.49
        bs.inputs['Specular IOR Level'].default_value = .35
        bs.inputs['Coat Roughness'].default_value = .27
    if textured:
        albedo, normal = _twill_maps()
        color = tree.nodes.new('ShaderNodeTexImage')
        color.image = albedo
        color.label = 'Two-over-two weave'
        color.location = (-560, 260)
        relief = tree.nodes.new('ShaderNodeTexImage')
        relief.image = normal
        relief.location = (-570, -100)
        tangent = tree.nodes.new('ShaderNodeNormalMap')
        tangent.inputs['Strength'].default_value = .32
        tangent.location = (-160, -100)
        tree.links.new(color.outputs['Color'], bs.inputs['Base Color'])
        tree.links.new(relief.outputs['Color'], tangent.inputs['Color'])
        tree.links.new(tangent.outputs['Normal'], bs.inputs['Normal'])
    return mat


def _mix(a, b, t):
    return a + (b - a) * t


def _smooth(lo, hi, x):
    t = max(0., min(1., (x-lo)/(hi-lo)))
    return t*t*(3-2*t)


def _between(a, b, t):
    return tuple(_mix(x, y, t) for x, y in zip(a,b))


def _at(rows, x):
    """Interpolate a table of physical longitudinal dimensions."""
    i = max(1, min(len(rows)-1, bisect_right([r[0] for r in rows], x)))
    a, b = rows[i-1:i+1]
    return _between(a, b, min(1., max(0., (x-a[0])/(b[0]-a[0]))))


def _mirror(rows, side):
    return [[Vector((p.x, side*p.y, p.z)) for p in row] for row in rows]


def _whole(rows):
    return _mirror(rows[1:], -1)[::-1] + rows


def _direction(before, at, after):
    a, b = (at-before).normalized(), (after-at).normalized()
    return (a+b).normalized()


def _shell(col, name, parts, mat, level, toe_joint=None, slots=(), fences=()):
    """Close paired skins with quad edge returns, optional moulded wing toe.

    The two tip spars share top and bottom panels below the slot. Replacing
    their facing edge returns here keeps the complete toe one hollow-free,
    manifold component, including the short transverse floor of the slot.
    """
    vertices, faces, coords = [], [], []
    offsets = []
    for part_idx, rings in enumerate(parts):
        count, k = len(rings), len(rings[0])
        assert all(len(row)==k for row in rings) and k%2==0
        half, offset = k//2, len(vertices)
        offsets.append(offset)
        vertices.extend(p for row in rings for p in row)
        centers = [sum(row, Vector())/k for row in rings]
        along = [0.]
        for a,b in zip(centers,centers[1:]):
            along.append(along[-1]+(b-a).length)
        arc=[]
        for row in rings:
            length=[0.]
            for a,b in zip(row,row[1:]+row[:1]):
                length.append(length[-1]+(b-a).length)
            arc.append(length)
        for i in range(count-1):
            for j in range(k):
                if any(i==strip and 1<=j<half-1 for strip in fences):continue
                if toe_joint is not None and i>=toe_joint and j==(half-1 if part_idx==0 else k-1):
                    continue
                if any(i==row and (lo<=j<hi or k-1-hi<=j<k-1-lo) for row,lo,hi in slots):
                    continue
                nxt=(j+1)%k
                faces.append((offset+i*k+j,offset+i*k+nxt,offset+(i+1)*k+nxt,offset+(i+1)*k+j))
                coords.append(((along[i],arc[i][j]),(along[i],arc[i][j+1]),
                               (along[i+1],arc[i+1][j+1]),(along[i+1],arc[i+1][j])))
        for i in (0,count-1):
            cap=rings[i]
            origin=(cap[0]+cap[-1])*.5
            axis=((cap[half-1]+cap[half])*.5-origin).normalized()
            thickness=sum(cap[:half],Vector())-sum(cap[half:],Vector())
            across=(thickness-axis*thickness.dot(axis)).normalized()
            for j in range(half-1):
                idx=[offset+i*k+j,offset+i*k+j+1,offset+i*k+k-2-j,offset+i*k+k-1-j]
                faces.append(idx)
                coords.append([((vertices[v]-origin).dot(axis),(vertices[v]-origin).dot(across)) for v in idx])
    for i,j0,j1 in slots:
        # Roll from upper to lower skin around the whole curved bleed. There
        # are no surfaces across the hole and no cap triangles on its ends.
        perimeter=[(i,j) for j in range(j0,j1+1)]
        perimeter += [(i+1,j) for j in range(j1,j0-1,-1)]
        arc=0.
        for (a,b),(c,d) in zip(perimeter,perimeter[1:]+perimeter[:1]):
            upper0,upper1=a*k+b,c*k+d
            lower0,lower1=a*k+k-1-b,c*k+k-1-d
            length=(vertices[upper1]-vertices[upper0]).length
            faces.append((upper0,upper1,lower1,lower0))
            coords.append(((arc,0),(arc+length,0),
                           (arc+length,(vertices[upper1]-vertices[lower1]).length),
                           (arc,(vertices[upper0]-vertices[lower0]).length)))
            arc+=length
    for strip in fences:
        # The wheel fence grows from a quad opening in the upper laminate.
        # Its outer skin, turned crest and root fillet share the mainplane.
        first,last=1,half-1
        boundary=[(strip,j) for j in range(first,last+1)]
        boundary += [(strip+1,j) for j in range(last,first-1,-1)]
        original=[i*k+j for i,j in boundary];previous=original
        def add_face(indices):
            faces.append(indices)
            coords.append([(vertices[index].x,vertices[index].z+.32*vertices[index].y) for index in indices])
        for h,width_ratio in ((.035,.86),(.12,.65),(.70,.51),(.954,.44),(1.,.34)):
            current=[]
            for i,j in boundary:
                p=vertices[i*k+j];q=_CHORD[j]
                centre_y=(vertices[strip*k+j].y+vertices[(strip+1)*k+j].y)*.5
                rise=_at(((.018,.003),(.085,.010),(.255,.055),(.55,.155),
                          (.84,.164),(.976,.164),(1.,.164)),q)[1]
                y=centre_y+(p.y-centre_y)*width_ratio
                current.append(len(vertices))
                # Sweep the rear seam forward into the tyre opening as it
                # rises. The returned crest and the root keep their own radii.
                rake=.057*h*(1.9-.9*h)*q*q
                vertices.append(Vector((p.x+.014*h*(1.-q)-rake,y,p.z+h*rise)))
            for j,a in enumerate(previous):
                n=(j+1)%len(current)
                add_face((a,previous[n],current[n],current[j]))
            previous=current
        n=last-first+1
        for j in range(n-1):add_face((previous[j],previous[j+1],previous[2*n-2-j],previous[2*n-1-j]))
    if toe_joint is not None:
        def ring_end(i):
            p,q=[o+i*k for o in offsets]
            return (p+half-1,q,q+k-1,p+half)
        def add_bridge(ids):
            faces.append(ids)
            coords.append([(vertices[v].x,vertices[v].z) for v in ids])
        for i in range(toe_joint,count-1):
            c,d=ring_end(i),ring_end(i+1)
            for a,b in ((0,1),(2,3)):
                add_bridge((c[a],c[b],d[b],d[a]))
        add_bridge(ring_end(toe_joint))
        add_bridge(ring_end(count-1))
    mesh=bpy.data.meshes.new(name+' | quad control mesh')
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    if any(n.type=='TEX_IMAGE' for n in mat.node_tree.nodes):
        uv=mesh.uv_layers.new(name='Twill in metres').data
        for poly, face_uv in zip(mesh.polygons, coords):
            for li, st in zip(poly.loop_indices,face_uv):
                uv[li].uv=(st[0]/.079,st[1]/.079)
    bm=bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    if bm.calc_volume(signed=True)<0:
        bmesh.ops.reverse_faces(bm,faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set('use_smooth',[True]*len(mesh.polygons))
    obj=bpy.data.objects.new(name,mesh)
    col.objects.link(obj)
    mesh.materials.append(mat)
    obj['assembly']='Aerodynamics'
    mod=obj.modifiers.new('Mould surface | Catmull-Clark','SUBSURF')
    mod.levels=level
    mod.render_levels=level
    mod.uv_smooth='PRESERVE_BOUNDARIES'
    return obj


def _laminate(col,name,rings,mat,level=1):
    return _shell(col,name,[rings],mat,level)


# Chord fractions and half-thickness weights. The leading and trailing
# returns remain finite; the leading control pair gives a round stagnation lip.
_CHORD=(0,.018,.085,.255,.55,.84,.976,1)
_GAUGE=(.09,.50,.87,1,.83,.43,.12,.049)


def _section(leading, trailing, gauge, camber=0., turn=0.):
    return Vector(leading),Vector(trailing),gauge,camber,turn


def _rings(sections):
    """A foil's gauge is normal to its local chord *and* its bent span."""
    mid=[]
    for lead, tail, gauge, camber, turn in sections:
        delta=tail-lead
        row=[]
        for q in _CHORD:
            bend=q+turn*sin(pi*q)
            row.append(Vector((_mix(lead.x,tail.x,q),lead.y+delta.y*bend,lead.z+delta.z*bend)))
        mid.append(row)
    rings=[]
    for i,row in enumerate(mid):
        above,below=[],[]
        for j,(p,q,h) in enumerate(zip(row,_CHORD,_GAUGE)):
            chord=_direction(row[max(0,j-1)],p,row[min(len(row)-1,j+1)])
            span=_direction(mid[max(0,i-1)][j],p,mid[min(len(mid)-1,i+1)][j])
            normal=chord.cross(span).normalized()
            crown=sections[i][3]*4*q*(1-q)
            gauge=sections[i][2]*h*.5
            above.append(p+normal*(crown+gauge))
            below.append(p+normal*(crown-gauge))
        rings.append(above+below[::-1])
    return rings


def _moving(obj, kind, pivot):
    obj['rb17Aero']=kind
    obj['rb17Pivot']=list(pivot)


def _front(col,carbon,satin,metal):
    # The outside fence clears the painted wheel cheek over its full chord
    # while sitting tautly aligned with the front fender outer flank.
    fence_offset=.0085
    # One moulded mainplane. Both leading-edge gulls descend to the outside
    # sill. Each toe rolls under a narrow fence moulded into the upper skin.
    # Each station gives span, fore X/Z, chord, aft span/Z, gauge and camber.
    main=[
        (0,-2.515,.100,.258,0,.084,.039,-.0065),
        (.125,-2.515,.100,.258,.125,.084,.039,-.0065),
        (.30,-2.500,.110,.258,.30,.094,.039,-.0065),
        (.48,-2.478,.133,.251,.48,.117,.038,-.0062),
        (.605,-2.454,.157,.232,.605,.141,.036,-.0058),
        (.651,-2.445,.164,.222,.651,.148,.030,-.0042),
        (.684,-2.437,.157,.218,.684,.141,.021,-.0027),
        (.705,-2.433,.142,.218,.705,.126,.014,-.0020),
        (.714,-2.432,.115,.218,.714,.099,.011,-.0013),
        (.714,-2.430,.089,.219,.714,.075,.010,-.0010),
        (.721,-2.426,.077,.220,.722,.062,.010,-.0010),
        (.751,-2.415,.077,.226,.752,.061,.011,-.0011),
        (.836,-2.376,.077,.257,.844,.062,.012,-.0011),
        (.908,-2.339,.080,.283,.930,.072,.012,-.0011),
        (.930,-2.325,.092,.295,.932,.080,.012,-.0010),
        (.948,-2.309,.103,.302,.949,.091,.011,-.0009),
        (.956,-2.299,.107,.306,.957,.096,.010,-.0008),
        (.970,-2.274,.105,.311,.971,.097,.009,-.0007),
        (.975,-2.265,.101,.313,.976,.093,.009,-.0006),
        (.977,-2.249,.088,.313,.977,.080,.008,-.0004),
        (.976,-2.238,.070,.310,.976,.064,.007,-.0002),
        (.974,-2.234,.055,.308,.974,.051,.006,-.0002)]
    mount_drop=.0105
    def get(rows):
        return [_section((x,y,z-mount_drop),(x+c,y1,z1-mount_drop),t,b,
                         .12*_smooth(.90,1.,y)) for y,x,z,c,y1,z1,t,b in rows]
    # The nose shoe locates the inboard foil. Outside the gull, the trailing
    # tool is located by the wheel spindle. Construct the full wing in those
    # installed coordinates before cutting the uprights into its laminate.
    sections=[]
    for leading,trailing,thickness,camber,bend in get(main):
        leading=installed_point(leading)
        trailing=installed_point(trailing)
        blend=_smooth(.735,.956,trailing.y)
        heel=FRONT_AXLE-FRONT_RADIUS+.025-.009*_smooth(.972,.988,trailing.y)
        trailing.x=_mix(trailing.x,heel,blend)
        leading.y+=fence_offset*_smooth(.760,.956,leading.y)
        trailing.y+=fence_offset*_smooth(.760,.956,trailing.y)
        sections.append((leading,trailing,thickness,camber,bend))
    rails=_whole(_rings(sections));mid=len(main)-1
    foot=next(i for i,r in enumerate(main) if r[0]==.956)
    mainplane=_shell(col,'Front | gull mainplane, rolled toes and integral wheel fences',[rails],carbon,1,
                     fences=(mid+foot,mid-foot-1))
    mainplane['rb17OnInstalledMould']=True
    mainplane['rb17WheelClearance']=True
    flap=[
        (0,-2.278,.105,.160,0,.147,.020,.003),
        (.14,-2.277,.105,.160,.14,.147,.020,.003),
        (.32,-2.264,.114,.161,.32,.156,.020,.003),
        (.48,-2.244,.137,.170,.48,.179,.020,.003),
        (.571,-2.228,.163,.181,.571,.205,.019,.0028),
        (.622,-2.216,.180,.185,.622,.222,.018,.0025),
        (.646,-2.204,.176,.185,.646,.215,.016,.0020),
        (.670,-2.193,.156,.185,.670,.190,.015,.0018),
        (.685,-2.177,.124,.185,.685,.152,.013,.0015),
        (.688,-2.154,.087,.184,.688,.109,.010,.0010),
        (.688,-2.150,.080,.183,.688,.102,.009,.0010)]
    active=_laminate(col,'Front | second gull element',_whole(_rings(get(flap))),carbon,1)
    _moving(active,'frontFlap',(-2.239,0,.116-mount_drop))
    # Airfoil-section crash-nose keel. The upper shoe flares into the
    # underside of the silver clamshell; its rear edge recedes at the waist.
    spar=[
        ((-2.432,0,.094),(-2.295,0,.084),.023),
        ((-2.432,0,.099),(-2.295,0,.087),.022),
        ((-2.420,0,.134),(-2.277,0,.121),.018),
        ((-2.382,0,.236),(-2.179,0,.263),.019),
        ((-2.367,0,.269),(-2.140,0,.315),.020),
        ((-2.373,0,.304),(-2.123,0,.352),.031),
        ((-2.401,0,.328),(-2.094,0,.382),.060),
        ((-2.451,0,.345),(-2.059,0,.402),.119),
        ((-2.476,0,.352),(-2.034,0,.412),.157)]
    _laminate(col,'Front | flared single centre keel',_rings([_section((a[0],0,a[2]-mount_drop*(1.-_smooth(.105,.347,a[2]))),
              (b[0],0,b[2]-mount_drop*(1.-_smooth(.105,.394,b[2]))),g) for a,b,g in spar]),carbon,1)
    for side,lab in ((-1,'L'),(1,'R')):
        # Transverse stay from the hanging nose return into the wheel fence.
        # The dark socket beds into the front face of the painted cheek.
        # A swept oval shank runs aft and outboard into the carbon upright.
        stay=[]
        for y,x,rx,rz in ((.878,-2.024,.0015,.0023),(.880,-2.025,.0038,.0067),
                (.883,-2.026,.006,.0112),(.889,-2.028,.0084,.0138),
                (.894,-2.029,.0090,.0142),(.899,-2.031,.008,.0125),
                (.906,-2.033,.0064,.0076),(.914,-2.035,.0048,.0046),
                (.926,-2.032,.0044,.0044),(.948,-2.023,.0044,.0044),
                (.968,-2.016,.0044,.0044)):
            y+=fence_offset*_smooth(.894,.956,y)
            angles=(.04,.28,.66,1.09,1.57,2.05,2.49,2.87,pi-.04)
            high=[Vector((x+rx*cos(a),y,.172+rz*sin(a))) for a in angles]
            low=[Vector((x+rx*cos(a),y,.172-rz*sin(a))) for a in angles]
            stay.append(high+low[::-1])
        _laminate(col,lab+' | front fence stay',_mirror(stay,side),satin,0)
        _round_pin(col,lab+' | front fence mounting ferrule',(-2.017,side*(.958+fence_offset),.172),
                   (-2.014,side*(.970+fence_offset),.172),.0072,satin)
        # Little slot-setting dogs sit in the overlap of the two gull foils.
        rows=[((x, .614,z-mount_drop),(x+.028,.614,z+.0015-mount_drop),g) for x,z,g in (
            (-2.245,.147,.010),(-2.243,.152,.009),(-2.230,.166,.006),
            (-2.213,.180,.008),(-2.209,.184,.010))]
        _laminate(col,lab+' | front slot setting link',_mirror(_rings([_section(*r) for r in rows]),side),satin,0)


# A floor station controls the whole cross section: keel, roof apex, its
# span, outer toe, toe span, side-floor width and knee height respectively.
_FLOOR=[
    (-1.351,.057,.143,.612,.056,.738,.482,.057),
    (-1.340,.057,.144,.612,.055,.740,.491,.056),
    (-1.134,.057,.151,.601,.052,.744,.602,.053),
    (-.855,.057,.160,.574,.057,.735,.717,.068),
    (-.625,.057,.167,.562,.064,.725,.807,.082),
    (-.415,.059,.176,.549,.066,.718,.895,.113),
    (-.326,.061,.179,.545,.066,.713,.949,.126),
    (-.263,.062,.181,.541,.064,.710,.963,.122),
    (.157,.067,.195,.518,.045,.684,.985,.043),
    (.346,.070,.199,.504,.041,.669,.990,.037),
    (.685,.079,.209,.476,.038,.647,.993,.037),
    (1.179,.096,.226,.446,.049,.604,.997,.038),
    (1.247,.099,.228,.441,.052,.598,.993,.044),
    (1.263,.100,.229,.440,.053,.597,.983,.049),
    (1.281,.101,.229,.438,.054,.594,.845,.054),
    (1.299,.102,.230,.437,.054,.591,.637,.060),
    (1.332,.103,.231,.435,.055,.589,.595,.063),
    (1.657,.116,.234,.410,.064,.580,.580,.064),
    (1.849,.164,.242,.396,.066,.583,.583,.066),
    (1.993,.216,.292,.383,.066,.589,.589,.066),
    (2.117,.262,.366,.366,.066,.607,.607,.066),
    (2.253,.318,.432,.342,.068,.626,.626,.068),
    (2.337,.352,.470,.322,.070,.651,.651,.070),
    (2.363,.362,.480,.314,.070,.661,.661,.070),
    (2.371,.365,.482,.311,.070,.664,.664,.070)]
_INNER_SPAN=(0,.22,.33,.57,.81,1)
_OUTLET_INNER=(0,.066,.34,.80,.988,1)
_THROAT_INNER=(0,.003,.024,.13,.71,1)
# Entries begin outside the apex. These returns curl inboard at the last
# two stations, forming the lower quadrant of each *open* diffuser exit.
_LIP_SPAN=(.25,.50,.72,.88,.99,1.07,1.12,1.145,1.095,1)
_LIP_HEIGHT=(.992,.934,.832,.688,.552,.402,.295,.173,.082,0)
_THROAT_SPAN=(.15,.34,.53,.73,.90,1)
_THROAT_HEIGHT=(.975,.899,.716,.432,.141,0)


def _floor_half(station):
    x,keel,apex,peak,toe,foot,width,sill=station
    peak=min(peak,.83*width)
    # The outer return is clipped by the front wheel cutout and develops
    # into the side sill. A narrow margin carries the rear shelf to the roll.
    foot=min(foot,width-min(.020,max(.013,(width-peak)*.09)))
    bell=_smooth(1.58,2.36,x)
    rows=[]
    for u,near,far in zip(_INNER_SPAN,_THROAT_INNER,_OUTLET_INNER):
        y=peak*u
        h=_mix(near,far,bell)
        sweep=bell*(.014*(1-_smooth(.03,.17,y))+.006*_smooth(.10,.29,y))
        rows.append(Vector((x+sweep,y,_mix(keel,apex,h))))
    for i,(u,h) in enumerate(zip(_LIP_SPAN,_LIP_HEIGHT)):
        if i<len(_THROAT_SPAN):
            yf=_mix(peak,foot,_THROAT_SPAN[i])
            zf=_mix(toe,apex,_THROAT_HEIGHT[i])
        else:
            factor=(.09,.40,.77,1)[i-len(_THROAT_SPAN)]
            yf=_mix(foot,width,factor)
            zf=_mix(toe,sill,_smooth(0,1,factor))
        y=_mix(yf,_mix(peak,width,u),bell)
        z=_mix(zf,_mix(toe,apex,h),bell)
        sweep=bell*(.007*(1-u)-.155*(1-h)**1.43)
        rows.append(Vector((x+sweep,y,z)))
    return rows


def _floor_skin():
    # The two curved transverse bleeds are moulded into the expanding bell.
    # The upstream opening follows the crown around its outer leg. The
    # shorter downstream opening remains on top. Each terminates in a radius.
    slots=[]
    mid=[]
    bleeds={2.117:(4,14,.017,.030),2.253:(3,10,.011,.021)}
    # Resolve the twisting saddle at the long toe and rolled diffuser entry.
    # Paired skins remain separated across the diagonals of the editable quads.
    stations=sorted([*_FLOOR,*(_at(_FLOOR,x) for x in (-.126,.020,1.708,1.764,1.809))])
    for station in stations:
        datum=station[0]
        if datum in bleeds:
            first,last,gap,sweep=bleeds[datum]
            entry=len(mid)+1
            center=len(_floor_half(station))-1
            slots.extend(((entry,center+first,center+last),(entry,center-last,center-first)))
            for layer in (-1.70,-1.,1.,1.70):
                half=[]
                for j in range(center+1):
                    u=max(0.,min(1.,(j-first)/(last-first)))
                    throat=sin(pi*u)**.64
                    x=datum+sweep*(u-.5)+layer*(.003+gap*throat)
                    p=_floor_half(_at(_FLOOR,x))[j]
                    # Slight normal turn of the upstream lip encourages flow
                    # into the opening. Supports follow the same physical bell.
                    p.z+=.0026*throat*(1 if layer==-1 else .24 if layer==-1.70 else 0)
                    half.append(p)
                mid.append([Vector((p.x,-p.y,p.z)) for p in half[1:][::-1]]+half)
        else:
            half=_floor_half(station)
            mid.append([Vector((p.x,-p.y,p.z)) for p in half[1:][::-1]]+half)
    rings=[]
    for i,row in enumerate(mid):
        upper,lower=[],[]
        for j,p in enumerate(row):
            across=_direction(row[max(0,j-1)],p,row[min(len(row)-1,j+1)])
            along=_direction(mid[max(0,i-1)][j],p,mid[min(len(mid)-1,i+1)][j])
            # The forward tool draws vertically. Sending its two skins along
            # a wheel-cutout normal would cross the narrow return at the foot.
            # The diffuser outlet curls through vertical and needs normal gauge.
            normal=along.cross(across).normalized()
            n=Vector((0.,0.,1.)).lerp(normal,_smooth(1.58,2.10,p.x)).normalized()
            gauge=.0033+.0007*_smooth(1.85,2.35,p.x)
            upper.append(p+n*gauge)
            lower.append(p-n*gauge)
        rings.append(upper+lower[::-1])
    return rings,slots


def _floor_z(x,y):
    half=_floor_half(_at(_FLOOR,x))
    for a,b in zip(half,half[1:]):
        if y<=b.y:
            return _mix(a.z,b.z,min(1.,max(0.,(y-a.y)/(b.y-a.y))))
    return half[-1].z


def _floor_parts(col,carbon,satin):
    mould,bleeds=_floor_skin()
    _shell(col,'Floor | continuous double Venturi undertray',[mould],carbon,1,slots=bleeds)
    rows=[]
    for x,bottom,top,width in ((1.278,.094,.101,.004),(1.302,.094,.103,.005),
            (1.44,.093,.110,.006),(1.77,.102,.136,.006),
            (1.992,.112,.199,.006),(2.034,.116,.215,.004)):
        upper,lower=[],[]
        for q,g in zip((0,.07,.5,.92,1),(.20,.79,1,1,.70)):
            z=_mix(bottom,top,q)
            upper.append(Vector((x,width*g*.5,z)))
            lower.append(Vector((x,-width*g*.5,z)))
        rows.append(upper+lower[::-1])
    _laminate(col,'Floor | central diffuser skeg',rows,satin,0)
    # Sculpted glossy carbon floor outer edge wing / rolled longitudinal strake
    # running along the exposed side floor sill ahead of the rear wheel arch
    # (daylight-levolant-sidepod.jpg & studio plate 004/005).
    for side,lab in ((-1,'L'),(1,'R')):
        strake=[]
        for x,y_in,y_out,h_lip in ((-.32,.932,.976,.007),(-.12,.948,.990,.013),
                (.18,.955,.995,.016),(.48,.958,.998,.017),(.78,.956,.998,.016),
                (1.02,.950,.995,.013),(1.16,.946,.990,.008)):
            z0=_floor_z(x,y_in)+.002
            p_in=Vector((x,y_in,z0))
            p_mid=Vector((x,_mix(y_in,y_out,.62),z0+.0035))
            p_tip=Vector((x,y_out,z0+h_lip))
            top=[p_in+Vector((0,0,.0028)),p_mid+Vector((0,0,.0030)),p_tip+Vector((0,-.0022,.0018)),p_tip+Vector((0,.0016,0))]
            bot=[p_tip+Vector((0,.0012,-.0032)),p_tip+Vector((0,-.0028,-.0032)),p_mid+Vector((0,0,-.0015)),p_in+Vector((0,0,-.0015))]
            strake.append(top+bot)
        _laminate(col,lab+' | floor outer edge strake',_mirror(strake,side),carbon,1)


def _inlet_vane(col,lab,sign,carbon):
    # Forward edge lies inside the wheel wake. The trailing edge curves
    # outboard at its foot. The blade is a cambered 6–8 mm laminate.
    # Height fraction, leading X/Y, trailing X/Y, skin gauge.
    sections=[
        (0,-1.274,.473,-.290,.945,.009),
        (.015,-1.276,.472,-.288,.945,.0091),
        (.087,-1.283,.468,-.276,.935,.008),
        (.225,-1.268,.472,-.286,.911,.008),
        (.383,-1.232,.490,-.340,.873,.0079),
        (.574,-1.154,.511,-.448,.828,.0076),
        (.783,-1.043,.552,-.580,.786,.0073),
        (.917,-.948,.599,-.662,.751,.0075),
        (.968,-.899,.624,-.700,.730,.0086),
        (1,-.869,.638,-.688,.716,.0086)]
    rings=[]
    for u,x0,y0,x1,y1,gauge in sections:
        above,below=[],[]
        direction=Vector((x1-x0,y1-y0,0)).normalized()
        n=Vector((-direction.y,direction.x,0))
        for q,h in zip(_CHORD,_GAUGE):
            x,y=_mix(x0,x1,q),_mix(y0,y1,q)
            xi,yi=_mix(-1.274,-.290,q),_mix(.473,.945,q)
            base=_floor_z(xi,yi)-.002
            # Shared upper rail under the forward lip of the silver sidepod.
            head=underside_height(_mix(-.869,-.688,q),_mix(.638,.716,q)) + _mix(.0072,.0057,q)
            z=_mix(base,head,u)
            p=Vector((x,y,z))+n*(.010*sin(pi*q))
            above.append(p+n*(gauge*h*.5))
            below.append(p-n*(gauge*h*.5))
        rings.append(above+below[::-1])
    _laminate(col,lab+' | swept inlet turning wall',_mirror(rings,sign),carbon,1)
    # The exposed portion of the inlet liner folds under the floor.
    lower=[]
    for q in (0,.025,.24,.56,.80,.945,.99,1):
        x,y=_mix(-1.272,-.290,q),_mix(.474,.944,q)
        top=_floor_z(x,y)+.002
        depth=.007+.043*_smooth(.48,.95,q)
        line=[]
        for h in (0,.12,.76,1):
            p=Vector((x,y,_mix(top,top-depth,h)))
            line.append(p)
        n=Vector((-.433,.901,0))
        hi=[p+n*(.0036 if j<2 else .0021) for j,p in enumerate(line)]
        lo=[p-n*(.0036 if j<2 else .0021) for j,p in enumerate(line)]
        lower.append(hi+lo[::-1])
    _laminate(col,lab+' | inlet lower shoe',_mirror(lower,sign),carbon)


def _sidepod_runout(col,lab,sign,carbon):
    # An integral fairing takes the narrow rear sidepod fork into the floor.
    # The upper and lower flanges follow their respective solid moulds; the
    # broad transverse fillet narrows to a thin wake at the aft end.
    rings=[]
    for u,width in ((0,.064),(.035,.058),(.15,.040),(.40,.033),
                    (.68,.038),(.88,.052),(.974,.071),(1,.074)):
        hi,lo=[],[]
        for q,h in zip(_CHORD,_GAUGE):
            xb,yb=_mix(.623,1.183,q),_mix(.664,.732,q)
            xt,yt=_mix(.585,.963,q),_mix(.684,.758,q)+.008*sin(pi*q)
            bz=_floor_z(xb,yb)+.001
            tz=underside_height(xt,yt)+_mix(.013,.009,q)
            x=_mix(xb,xt,u)
            y=_mix(yb,yt,u)-.009*sin(pi*u)*sin(pi*q)
            z=_mix(bz,tz,u)
            half=width*.5*h
            hi.append(Vector((x,y+half,z)))
            lo.append(Vector((x,y-half,z)))
        rings.append(hi+lo[::-1])
    _laminate(col,lab+' | rear sidepod runout to floor',_mirror(rings,sign),carbon)


def _rear_tyre_guide(col,lab,sign,carbon):
    # The lower arch is open to air. A single sheet contacts the outer
    # floor on its long leading root and again on the narrow rear foot.
    # X position, height of top and bottom above the outer floor.
    profile=[
        (.724,.006,-.001),(.743,.010,-.001),(.798,.049,-.001),
        (.869,.124,-.001),(.950,.221,-.001),(.965,.239,.018),
        (.993,.272,.062),(1.027,.294,.081),(1.078,.304,.086),
        (1.159,.309,.088),(1.186,.309,.088),(1.192,.306,.088),
        (1.195,.270,.086),(1.203,.183,.085),(1.214,.115,.078),
        (1.228,.057,.025),(1.235,.034,-.001),(1.247,.012,-.001),
        (1.251,.007,-.001)]
    rings=[]
    for x,high,low in profile:
        y=.930+.040*(x-.723)/.528
        base=_floor_z(x,y)+.002
        up,down=[],[]
        for q,g in zip((0,.045,.52,.95,1),(.19,.84,1,.84,.20)):
            p=Vector((x,y+.0018*sin(pi*q),base+_mix(low,high,q)))
            half=.0035*g*(.36+.64*_smooth(0,.040,high-low))
            up.append(p+Vector((0,half,0)));down.append(p-Vector((0,half,0)))
        rings.append(up+down[::-1])
    _laminate(col,lab+' | rear wheel deflector with arched lower edge',_mirror(rings,sign),carbon)


def _extractor(col,lab,sign,carbon,satin):
    # Free leading and trailing edges roll up together to form an inner
    # cheek alongside the exhaust. The outer winglet floats above the roof.
    # Span and height of trailing edge, aft X, chord, height gain, in-sweep.
    plan=[
        (.180,.573,2.307,.092,.009,-.012),(.179,.570,2.313,.094,.009,-.012),
        (.173,.551,2.341,.104,.015,-.010),(.157,.505,2.391,.119,.026,-.009),
        (.149,.488,2.406,.133,.035,-.006),(.163,.490,2.412,.141,.038,-.004),
        (.213,.514,2.416,.158,.043,.000),(.309,.532,2.418,.168,.045,.002),
        (.415,.524,2.415,.165,.043,.004),(.524,.491,2.407,.157,.040,.006),
        (.601,.450,2.392,.143,.036,.010),(.630,.424,2.375,.126,.032,.013),
        (.633,.418,2.369,.122,.031,.013)]
    rows=[]
    for i,(y,z,x,chord,rise,shift) in enumerate(plan):
        rows.append(_section((x-chord,y-shift,z-rise),(x,y,z),.0043+.006*_smooth(.25,.57,i/(len(plan)-1)),-.0028))
    _laminate(col,lab+' | upper diffuser extraction winglet',_mirror(_rings(rows),sign),carbon,1)
    for i,y in enumerate((.277,.383)):
        foot=_floor_z(2.285,y)
        rz=.498 if i==0 else .497
        rows=[_section((2.276,y,foot-.004),(2.326,y,foot+.016),.011),
              _section((2.277,y,foot+.001),(2.327,y,foot+.019),.009),
              _section((2.280,y+.001,rz-.012),(2.328,y+.003,rz+.001),.007),
              _section((2.280,y+.001,rz-.006),(2.329,y+.003,rz+.007),.008)]
        _laminate(col,lab+f' | diffuser slot stay {i+1}',_mirror(_rings(rows),sign),satin,0)


# Rear-wing tooling is dimensioned at the trailing edge of the aft element.
# Span, trailing Z/X, projected chord, inward/downward camber-line drop,
# aft gauge, forward chord, forward-to-aft stagger, and forward leading inset.
_REAR_CENTER=[
    (0,.792,2.488,.158,0,.110,.020,.092,.008,0),
    (.068,.791,2.488,.158,0,.110,.020,.092,.008,0),
    (.132,.785,2.489,.158,0,.111,.020,.091,.008,0),
    (.205,.772,2.491,.159,0,.112,.021,.090,.008,0),
    (.275,.762,2.490,.159,0,.112,.021,.090,.008,0),
    (.425,.760,2.486,.158,0,.110,.021,.090,.006,0),
    (.649,.755,2.474,.156,.001,.106,.021,.089,.003,0),
    (.754,.751,2.464,.155,.003,.102,.021,.088,-.001,0),
    (.790,.750,2.459,.154,.004,.099,.021,.087,-.003,.001),
    (.796,.750,2.458,.154,.004,.099,.021,.087,-.003,.001)]
_REAR_RETURN=[
    (.792,.750,2.459,.154,.004,.099,.021,.087,-.003,.001),
    (.798,.750,2.458,.153,.004,.099,.021,.087,-.004,.001),
    (.853,.744,2.444,.150,.007,.093,.021,.086,-.010,.002),
    (.902,.732,2.424,.145,.014,.078,.021,.084,-.018,.004),
    (.930,.709,2.408,.143,.018,.064,.020,.082,-.024,.008),
    (.953,.666,2.396,.145,.023,.048,.019,.082,-.028,.012),
    (.969,.577,2.380,.152,.023,.024,.018,.084,-.028,.016),
    (.984,.486,2.357,.153,.018,.010,.018,.086,-.027,.017),
    (.982,.444,2.346,.152,.016,.005,.018,.086,-.023,.017),
    (.968,.400,2.333,.151,.013,.003,.018,.086,-.020,.016),
    (.958,.331,2.310,.148,.011,.002,.017,.085,-.016,.015),
    (.953,.201,2.269,.141,.009,.003,.017,.084,-.015,.014),
    (.951,.151,2.253,.139,.009,.004,.017,.084,-.015,.014),
    (.949,.140,2.250,.138,.009,.004,.017,.084,-.015,.014),
    (.949,.132,2.248,.137,.009,.004,.017,.084,-.016,.013),
    (.948,.113,2.241,.136,.008,.005,.017,.083,-.016,.011),
    (.946,.081,2.231,.134,.008,.005,.017,.077,-.016,.008),
    (.945,.065,2.222,.132,.008,.006,.016,.066,-.015,.006),
    (.945,.063,2.221,.131,.008,.006,.015,.063,-.015,.006)]


def _rear_sections(rows,forward):
    sections=[]
    for y,z,x,c,dy,dz,t,cf,stagger,inset in rows:
        start=Vector((x-c,y-dy,z-dz))
        flat=1.-_smooth(.80,.964,y)*_smooth(.10,.35,.8-z)
        if forward:
            # Nest the forward element tightly under the aft element's leading
            # edge so the wing reads as one blended, continuous high-camber
            # carbon loop from tail view without a glaring bright horizontal slit.
            a=start+Vector((.008-cf,inset*.78,-(.013*flat+.0020)))
            b=start+Vector((stagger,inset,-(.0085*flat+.0015)))
            sections.append(_section(a,b,t*.74,-.0022*flat))
        else:
            sections.append(_section(start,(x,y,z),t,-.010*flat))
    return sections


def _round_pin(col,name,start,finish,radius,material):
    a,b=Vector(start),Vector(finish)
    axis=(b-a).normalized()
    v=axis.cross(Vector((0,0,1)))
    if v.length<.05:
        v=axis.cross(Vector((0,1,0)))
    v.normalize()
    w=axis.cross(v).normalized()
    # Matched cap rows give the pin a finite turned radius at either end.
    from math import cos
    angles=(.06,.34,.86,pi/2,2.28,2.80,pi-.06)
    rows=[]
    for f,d in ((0,.87),(.035,.99),(.18,1),(.82,1),(.965,.99),(1,.87)):
        mid=a.lerp(b,f)
        hi=[mid+(v*cos(k)+w*sin(k))*(radius*d) for k in angles]
        lo=[mid+(v*cos(k)-w*sin(k))*(radius*d) for k in angles]
        rows.append(hi+lo[::-1])
    return _laminate(col,name,rows,material,0)


def _swan(col,lab,side,outer,carbon):
    # Each swan neck departs the top of the cowling, crosses the forward
    # wing and doubles back onto the top-side mounting pad of the aft foil.
    if outer:
        front=(2.076,.764,.660)
        rear=(2.194,.795,.608)
        widths=(.040,.033,.024,.019,.018,.018,.019,.022,.021)
        a=[front,(2.082,.766,.676),(2.104,.770,.708),
           (2.138,.777,.724),(2.196,.789,.729),(2.272,.802,.729),
           (2.312,.810,.726),(2.332,.816,.716),(2.344,.818,.700)]
        b=[rear,(2.193,.795,.626),(2.194,.796,.674),
           (2.210,.797,.689),(2.248,.800,.694),(2.298,.808,.698),
           (2.304,.807,.702),(2.316,.810,.698),(2.324,.814,.686)]
    else:
        front=(1.974,.142,.588)
        rear=(2.165,.133,.570)
        widths=(.027,.023,.018,.014,.014,.014,.014,.018,.016)
        a=[front,(1.981,.141,.618),(2.008,.140,.688),
           (2.054,.139,.726),(2.116,.137,.746),(2.212,.136,.752),
           (2.305,.134,.752),(2.352,.132,.744),(2.374,.131,.730)]
        b=[rear,(2.165,.133,.600),(2.170,.133,.666),
           (2.192,.133,.698),(2.228,.133,.712),(2.280,.133,.720),
           (2.327,.133,.721),(2.352,.133,.721),(2.352,.133,.712)]
    rows=[]
    for start,end,width in zip(a,b,widths):
        center=[Vector(start).lerp(Vector(end),q) for q in _CHORD]
        hi=[p+Vector((0,width*.5*h,0)) for p,h in zip(center,_GAUGE)]
        lo=[p-Vector((0,width*.5*h,0)) for p,h in zip(center,_GAUGE)]
        rows.append(hi+lo[::-1])
    _laminate(col,lab+' | '+('outer' if outer else 'inner')+' swan-neck wing mount',_mirror(rows,side),carbon)


def _lamp_strip(col,lab,side,beam,carbon,ruby,led):
    # Separate replaceable co-extruded lens between the beam's black lips.
    # This remains a continuous guide with softly rounded optical endcaps.
    beam=[_at(beam,y) for y in (.650,.656,.670,.738,.846,.922,.938,.948)]
    for name,offset,depth,height,material in (
            ('smoked red lens',.001,.0052,.0076,ruby),
            ('rear LED light guide',.0046,.0026,.0042,led)):
        rows=[]
        for y,z,x,c,r in beam:
            xc=x+c+offset
            center=z+r
            end=min(_smooth(.649,.662,y),1.-_smooth(.938,.949,y))
            g=.13+.87*end
            top=[Vector((xc+depth*q,y,center+height*g*h)) for q,h in
                 ((-1,.36),(-.76,.89),(-.36,1),(.61,1),(1,.63))]
            bot=[Vector((p.x,y,2*center-p.z)) for p in top]
            rows.append(top+bot[::-1])
        _laminate(col,lab+' | '+name,_mirror(rows,side),material)


def _upper_wing_lamp(col,lab,side,ruby,led):
    # Iconic smoked-red upper rear-wing brake-light strips tucked strictly into
    # the vertical rear trailing face of the upper element (invisible from front).
    spine=_REAR_CENTER[5:]+_REAR_RETURN[1:6]
    ys=(.610,.630,.670,.730,.792,.850,.898,.928,.942)
    samples=[_at(spine,y) for y in ys]
    for name,offset,depth,height,material in (
            ('upper wing smoked red brake lens',-.0026,.0032,.0036,ruby),
            ('upper wing LED brake guide',-.0006,.0016,.0020,led)):
        rows=[]
        for row in samples:
            y,z,x=row[0],row[1],row[2]
            xc=x+offset
            zc=z-.0095
            end=min(_smooth(.608,.638,y),1.-_smooth(.928,.944,y))
            g=.14+.86*end
            top=[Vector((xc+depth*q,y,zc+height*g*h)) for q,h in
                 ((-1,.36),(-.76,.89),(-.36,1),(.61,1),(1,.63))]
            bot=[Vector((p.x,y,2*zc-p.z)) for p in top]
            rows.append(top+bot[::-1])
        _laminate(col,lab+' | '+name,_mirror(rows,side),material)


def _rear_wing(col,carbon,satin,steel,ruby,led,upper_ruby,upper_led):
    front=_whole(_rings(_rear_sections(_REAR_CENTER,True)))
    rear=_whole(_rings(_rear_sections(_REAR_CENTER,False)))
    _laminate(col,'Rear | fixed leading element',front,carbon,1)
    active=_laminate(col,'Rear | pivoting trailing element',rear,carbon,1)
    _moving(active,'rearWing',(2.368,0,.730))
    foretip=_rings(_rear_sections(_REAR_RETURN,True))
    afttip=_rings(_rear_sections(_REAR_RETURN,False))
    for side,lab in ((-1,'L'),(1,'R')):
        _shell(col,lab+' | moulded two-element wing return',[_mirror(foretip,side),_mirror(afttip,side)],
               carbon,1,toe_joint=14)
        _swan(col,lab,side,False,carbon)
        _swan(col,lab,side,True,carbon)
        # Slot brackets can be seen both above the deck and between the
        # vertical carbon elements. A shoulder bolt passes through each end.
        for i,(x,y,z) in enumerate(((2.335,.144,.704),(2.305,.797,.668))):
            rows=[_section((x-.036,y,z-.011),(x-.014,y,z-.007),.010),
                  _section((x-.034,y,z-.008),(x-.012,y,z-.004),.008),
                  _section((x+.012,y,z+.017),(x+.032,y,z+.019),.008),
                  _section((x+.014,y,z+.020),(x+.034,y,z+.022),.010)]
            _laminate(col,lab+f' | wing slot bracket {i+1}',_mirror(_rings(rows),side),satin,0)
        _round_pin(col,lab+' | return slot spacing pin',(2.169,side*.954,.498),(2.223,side*.975,.501),.004,steel)
        # The beam plane is staggered into the side wall of the diffuser,
        # where its wide root acts as a structural gusset.
        beam=[(.609,.300,2.136,.139,.026),(.617,.302,2.139,.139,.025),
              (.635,.307,2.143,.139,.024),(.715,.318,2.149,.134,.022),
              (.841,.338,2.156,.124,.019),(.921,.354,2.160,.117,.015),
              (.947,.358,2.165,.111,.012),(.956,.361,2.169,.107,.011)]
        # The upright attachment is higher than the joint on the diffuser.
        # The optical axis follows this 10.5-degree outward rise.
        beam=[(y,z-.053*(.953-y),x,c,r) for y,z,x,c,r in beam]
        sec=[_section((x,y,z),(x+c,y,z+r),.020,-.003) for y,z,x,c,r in beam]
        _laminate(col,lab+' | transverse rear light beam',_mirror(_rings(sec),side),carbon)
        _lamp_strip(col,lab,side,beam,carbon,ruby,led)
        _upper_wing_lamp(col,lab,side,upper_ruby,upper_led)


def _pressure_return(col,carbon):
    # Behind the short grey nose-lip return, a carbon ceiling accelerates air
    # toward the under-nose channels. Its outside quarter folds into the cheek.
    from surfacing import nose_roll
    from coachwork_master import U_MIN,_across
    rows=[]
    for y in (0.,.095,.19,.27,.34,.42,.453,.49,.55,.60,.635,.666,.698,.730,.755):
        lip=nose_roll(_across(U_MIN,y))[-1]
        x1=-2.032+.077*_smooth(.49,.755,y)
        z1=.409+.047*_smooth(.22,.62,y)-.033*_smooth(.635,.755,y)
        hi=[];lo=[]
        for q in (0.,.028,.255,.55,.845,.973,1.):
            p=Vector((_mix(lip.x+.0013,x1,q),lip.y,_mix(lip.z-.0022,z1,q)-.0029*sin(pi*q)))
            hi.append(p+Vector((0,0,.0015)));lo.append(p-Vector((0,0,.0015)))
        rows.append(hi+lo[::-1])
    _laminate(col,'Front | lower bonnet pressure surface',_whole(rows),carbon)


def _centre_tub(col,carbon,satin):
    # The outer monocoque carries both axles. The top skin drops into the
    # cabin floor between the rolled side sills to leave room for the seats.
    # The upper front bulkheads rise under the service bonnet and its plinth.
    # X, half width, lower and upper wall heights, cockpit recess factor.
    shape=[
        (-2.044,.255,.402,.431,0),(-2.027,.246,.404,.437,0),
        (-1.983,.211,.380,.458,0),(-1.894,.205,.282,.490,0),
        (-1.811,.199,.193,.510,0),(-1.680,.210,.142,.528,0),
        (-1.553,.227,.123,.543,0),(-1.276,.208,.113,.568,0),
        (-1.155,.240,.112,.576,0),
        (-1.045,.333,.109,.563,.01),(-.824,.389,.106,.560,.09),
        (-.643,.430,.101,.562,.79),(-.506,.440,.101,.561,1),
        (-.296,.442,.101,.560,1),(-.038,.439,.103,.556,1),
        (.363,.411,.105,.552,.91),
        (.554,.400,.109,.554,.26),(.739,.384,.119,.559,0),
        (.977,.350,.149,.569,0),(1.165,.317,.172,.576,0),
        (1.275,.278,.187,.584,0),(1.431,.233,.214,.591,0),
        (1.656,.197,.227,.589,0),
        (1.818,.184,.246,.548,0),
        (2.093,.126,.295,.476,0),
        (2.240,.101,.329,.458,0),(2.370,.080,.363,.447,0),
        (2.441,.066,.364,.434,0),(2.470,.062,.353,.434,0),
        (2.476,.061,.352,.433,0)]
    # Fractions across each half, bottom rise, upper exterior crown and
    # top-side recess. The narrow aft structure becomes a shield in section.
    cross=[(0,0,1,.099),(.58,.019,1,.104),
           (.72,.047,.998,.136),(.814,.097,.994,.267),(.861,.147,.992,.827),
           (.899,.226,.992,.980),
           (1,.453,.842,.837)]
    rings=[]
    for x,w,base,top,interior in shape:
        high,low=[],[]
        shield=_smooth(2.2,2.47,x)
        for u,zlo,zhi,well in cross:
            y=w*u
            lower=_mix(zlo,.013+.54*u**1.66,shield)
            upper=_mix(_mix(zhi,well,interior),1.-.08*u**5,shield)
            # Physical shield bottom sits forward of the upper rim by 11 mm.
            px0=x-.011*shield*(1-lower)
            px1=x-.011*shield*(1-upper)
            low.append(Vector((px0,y,_mix(base,top,lower))))
            high.append(Vector((px1,y,_mix(base,top,upper))))
        top_row=[Vector((p.x,-p.y,p.z)) for p in high[1:][::-1]]+high
        lower_row=[Vector((p.x,-p.y,p.z)) for p in low[1:][::-1]]+low
        rings.append(top_row+lower_row[::-1])
    _laminate(col,'Structure | nose box, cockpit tub and rear impact spine',rings,satin)
    # Rear removable carbon closeout curls over the top sides of the spine.
    rows=[]
    for x,w,upper,lower in (
        (2.171,.167,.537,.465),(2.193,.168,.534,.464),(2.252,.164,.526,.459),
        (2.331,.151,.512,.454),(2.408,.114,.475,.412),(2.455,.075,.448,.396),
        (2.474,.069,.440,.395),(2.478,.067,.440,.395)):
        profile=[(0,.65),(.36,.66),(.71,.81),(.925,1),(.979,.985),
                 (1,.909),(1,.56),(.995,.21),(.984,0)]
        half=[Vector((x,w*f,_mix(lower,upper,h))) for f,h in profile]
        row=[Vector((p.x,-p.y,p.z)) for p in half[1:][::-1]]+half
        top_skin=[];bottom_skin=[]
        for j,p in enumerate(row):
            tangent=_direction(row[max(0,j-1)],p,row[min(len(row)-1,j+1)])
            normal=Vector((0,-tangent.z,tangent.y)).normalized()
            top_skin.append(p+normal*.0022);bottom_skin.append(p-normal*.0022)
        rows.append(top_skin+bottom_skin[::-1])
    _laminate(col,'Rear | removable impact closeout',rows,carbon)


def _annular(col,name,outline,profiles,material):
    """A pressed rim with a real return into its recessed opening."""
    verts=[];faces=[]
    for x,sc in profiles:
        verts.extend((x,sc*y,.400+sc*(z-.400)) for y,z in outline)
    k=len(outline)
    for i in range(len(profiles)):
        ni=(i+1)%len(profiles)
        for j in range(k):
            nj=(j+1)%k
            faces.append((i*k+j,ni*k+j,ni*k+nj,i*k+nj))
    mesh=bpy.data.meshes.new(name+' | quad control mesh');mesh.from_pydata(verts,[],faces)
    obj=bpy.data.objects.new(name,mesh);col.objects.link(obj);mesh.materials.append(material)
    bm=bmesh.new();bm.from_mesh(mesh);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(mesh);bm.free()
    mesh.polygons.foreach_set('use_smooth',[True]*len(mesh.polygons))
    mod=obj.modifiers.new('Pressed radii | Catmull-Clark','SUBSURF')
    mod.levels=1;mod.render_levels=1;obj['assembly']='Aerodynamics'


def _impact_end(col,satin,steel,black,ruby,led):
    half=[(0,.433),(.031,.433),(.052,.431),(.059,.425),(.058,.404),(.055,.395),
          (.045,.383),(.031,.370),(.015,.359),(0,.356)]
    contour=half+ [(-y,z) for y,z in half[-2:0:-1]]
    _annular(col,'Rear | recessed titanium impact-plate rim',contour,
             [(2.486,.996),(2.491,1),(2.495,.987),(2.496,.951),
              (2.496,.891),(2.494,.854),(2.491,.844),(2.485,.845)],steel)
    # A pressed shield sits in the recess. Its return slopes down into the
    # pocket beneath the top lip while the lower captive pin stays accessible.
    dish=[]
    for z,width,depth in ((.358,.006,.000),(.362,.014,.001),(.371,.026,.0015),
              (.385,.042,.003),(.398,.050,.009),(.410,.052,.014),
              (.420,.053,.014),(.425,.051,.0095),(.428,.046,.005)):
        front=[];back=[]
        for u in (-1,-.91,-.66,-.32,0,.32,.66,.91,1):
            x=2.492-depth*(1-u*u)**.82
            p=Vector((x,width*u,z))
            front.append(p);back.append(p-Vector((.0021,0,0)))
        dish.append(front+back[::-1])
    _laminate(col,'Rear | pressed impact-plate recess',dish,steel)
    for sign in (-1,1):
        _round_pin(col,('L' if sign<0 else 'R')+' | recessed impact-plate fixing',
                   (2.483,sign*.033,.402),(2.491,sign*.033,.402),.0053,steel)
    _round_pin(col,'Rear | impact-plate mounting socket',(2.483,0,.371),(2.495,0,.371),.0088,black)
    _round_pin(col,'Rear | captive impact-plate retainer',(2.491,0,.371),(2.496,0,.371),.0052,steel)
    # The narrow rain light drops into its own moulded bracket below the
    # crash plate. The carrier tapers down toward the top of the central skeg.
    tabs=[]
    for z,x0,x1,g in ((.297,2.437,2.448,.009),(.300,2.436,2.450,.014),
                        (.333,2.448,2.462,.018),(.351,2.457,2.474,.020),
                        (.366,2.458,2.478,.019)):
        tabs.append(_section((x0,0,z),(x1,0,z+.001),g))
    _laminate(col,'Rear | rain-light carrier',_rings(tabs),satin,0)
    for name,g,off,mat in (('rain light ruby lens',.009,.0005,ruby),('rain light emitter',.0053,.0019,led)):
        rows=[]
        for t,r in ((0,.47),(.07,1),(.90,1),(1,.52)):
            x=_mix(2.451,2.462,t)+off;z=_mix(.306,.336,t)
            hi=[Vector((x+d, g*.5*r,z)) for d in (-.003,-.002,.0005,.0015)]
            lo=[Vector((p.x,-p.y,p.z)) for p in hi]
            rows.append(hi+lo[::-1])
        _laminate(col,'Rear | '+name,rows,mat)


def build():
    col=bpy.data.collections.new('Aerodynamics')
    bpy.context.scene.collection.children.link(col)
    carbon=_material('Exposed carbon | aero',(.012,.013,.015),.345,.015,.15,textured=True)
    duct=_material('Matte twill carbon | duct',(.011,.012,.014),.42,0,.055,textured=True)
    satin=_material('Satin structural carbon',(.0080,.0093,.0110),.41,0,.047)
    steel=_material('Bead-blasted titanium',(.315,.328,.352),.34,.87)
    black=_material('Black oxide steel',(.025,.028,.030),.39,.72)
    ruby=_material('Ruby lens | rear optic',(.22,.0030,.007),.14,.05,.70)
    led=_material('Rear LED | running guide',(.88,.0015,.0080),.22,.00,.15,2.40)
    upper_ruby=_material('Smoked ruby | upper wing brake lens',(.14,.0020,.005),.12,.05,.78)
    upper_led=_material('Upper wing LED | smoked brake guide',(.72,.0012,.0065),.20,.00,.15,1.25)
    for m,zone in ((carbon,'CARBON'),(duct,'CARBON'),(satin,'CARBON'),(steel,'METAL'),
                   (black,'METAL'),(ruby,'TAILLIGHT'),(led,'TAILLIGHT'),
                   (upper_ruby,'TAILLIGHT'),(upper_led,'TAILLIGHT')):
        m['rb17Zone']=zone
    _front(col,carbon,satin,steel)
    _pressure_return(col,duct)
    _centre_tub(col,carbon,satin)
    _floor_parts(col,carbon,satin)
    for sign,lab in ((-1,'L'),(1,'R')):
        _inlet_vane(col,lab,sign,duct)
        _sidepod_runout(col,lab,sign,duct)
        _rear_tyre_guide(col,lab,sign,carbon)
        _extractor(col,lab,sign,carbon,satin)
        # Diagonal carbon floor stay rod ahead of rear wheel (visible in profile & daylight).
        _round_pin(col,lab+' | sidepod floor stay rod',(.535,sign*.882,.265),(.688,sign*.968,.044),.0026,satin)
    _rear_wing(col,carbon,satin,steel,ruby,led,upper_ruby,upper_led)
    _impact_end(col,satin,steel,black,ruby,led)
    return col
