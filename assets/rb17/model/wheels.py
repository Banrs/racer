"""Parametric RB17 wheels, in metres. Blender axis X points back and Z points up.

The tyre and carbon barrel use profiles of revolution. The wheel centre is one closed
ten-window Catmull-Clark control cage. The four assemblies share axle-specific
mesh data. Change axle positions and rolling radii in package.py first.
The installation uses the same package datums as the body and the native export.

RBAT lists 18-inch carbon wheels with Michelin slick/wet tyres. Its optional
20-inch fitment uses a treaded tyre. This exterior depicts the standard slick.
Source: https://www.redbulladvancedtechnologies.com/projects/rb17
"""
from math import cos, pi, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Vector

from package import (
    FRONT_AXLE, FRONT_HALF_TRACK, FRONT_RADIUS, FRONT_TYRE_WIDTH,
    REAR_AXLE, REAR_HALF_TRACK, REAR_RADIUS, REAR_TYRE_WIDTH,
    RIM_BEAD_DIAMETER, RIM_FLANGE_RADIUS,
)
import suspension

TAU = 2 * pi
AXLES = {
    "Front": (FRONT_AXLE, FRONT_HALF_TRACK, FRONT_RADIUS, FRONT_TYRE_WIDTH),
    "Rear": (REAR_AXLE, REAR_HALF_TRACK, REAR_RADIUS, REAR_TYRE_WIDTH),
}


def _smooth(mesh):
    for face in mesh.polygons:
        face.use_smooth = True


def _material(name, color, metallic, roughness, coat=0.0):
    mat = bpy.data.materials.new("Wheel · " + name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Coat Weight"].default_value = coat
    shader.inputs["Coat Roughness"].default_value = .24
    return mat


def _normal_pixels(height, metres_x, metres_y):
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2 * metres_x)
    # PNG row coordinates increase downwards. glTF tangent Y increases with V.
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / (2 * metres_y)
    inv = 1 / np.sqrt(1 + dx * dx + dy * dy)
    return np.uint8(np.clip((np.stack((-dx * inv, dy * inv, inv), axis=2) + 1) * 127.5, 0, 255))


def _texture_node(mat, img, name, colorspace):
    with TemporaryDirectory() as folder:
        path = Path(folder) / (name + ".png")
        img.save(path, compress_level=9)
        packed = bpy.data.images.load(str(path), check_existing=False)
        packed.name = name
        packed.colorspace_settings.name = colorspace
        packed.pack()
    nodes = mat.node_tree.nodes
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = packed
    texture.label = name
    return texture


def _normal_texture(mat, img, name):
    texture = _texture_node(mat, img, name, "Non-Color")
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    normal = nodes.new("ShaderNodeNormalMap")
    links.new(texture.outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], nodes.get("Principled BSDF").inputs["Normal"])


def _wheel_maps(materials):
    # Texture generation is optional for Blender distributions without Pillow.
    # Packed maps in the saved master and GLB travel with the model.
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont
    except ImportError:
        return
    size = 256
    y, x = np.mgrid[:size, :size].astype(np.float32)
    period = size / 4
    uu = (x + y) / period
    vv = (x - y) / period
    over = ((np.floor(uu) - np.floor(vv)).astype(np.int32) % 4) < 2
    axial = np.where(over, uu, vv)
    transverse = np.where(over, vv, uu)
    ridge = np.maximum(0, np.sin(pi * np.mod(axial, 1))) ** .7
    fine = .90 + .10 * np.cos(TAU * axial * 12)
    cloth = .000045 * ridge * fine * (.73 + .27 * np.sin(pi * np.mod(transverse, 1)))
    _normal_texture(materials["carbon"], Image.fromarray(_normal_pixels(cloth, .0126 / size, .0126 / size)), "Spoke twill 2×2")
    ply = materials["carbon"]
    bundling = np.where(over, .88, 1.13) * (.96 + .065 * ridge) * (.985 + .015 * fine)
    base = np.asarray(ply.diffuse_color[:3], dtype=np.float32)
    reflectance = base * bundling[:,:,None]
    srgb = np.uint8(np.clip((1.055 * reflectance**(1/2.4) - .055) * 255, 0, 255))
    color = _texture_node(ply, Image.fromarray(srgb), "Graphite filament bundles", "sRGB")
    ply.node_tree.links.new(color.outputs["Color"], ply.node_tree.nodes.get("Principled BSDF").inputs["Base Color"])

    # Carbon–carbon friction material has a burnished contact face. V maps to
    # radius on both sides of the brake ring. These small variations survive GLB.
    ry, rx = np.mgrid[:160, :1024].astype(np.float32)
    angle = TAU * rx / 1024
    rr = ry / 160
    pore = np.random.default_rng(46).uniform(-1,1,rx.shape).astype(np.float32)
    trace = .030*np.cos(60*angle + 4.1*rr) + .014*np.cos(109*angle + 1.6*rr)
    glaze = .012*np.cos(TAU * (rr*18 + .11*np.sin(6*angle))) + .015*pore
    brake = materials["disc"]
    reflectance = np.asarray(brake.diffuse_color[:3]) * (1. + trace + glaze)[:,:,None]
    srgb = np.uint8(np.clip((1.055 * reflectance**(1/2.4) - .055) * 255, 0, 255))
    carbon = _texture_node(brake, Image.fromarray(srgb), "Carbon friction track", "sRGB")
    brake.node_tree.links.new(carbon.outputs["Color"], brake.node_tree.nodes.get("Principled BSDF").inputs["Base Color"])

    w, h = 4096, 512
    relief = Image.new("L", (w, h))
    draw = ImageDraw.Draw(relief)
    font_path = next((str(p) for p in (
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
        Path("/Library/Fonts/Arial Bold Italic.ttf"), Path("C:/Windows/Fonts/arialbi.ttf"),
    ) if p.is_file()), None)

    def font(size):
        try:
            return ImageFont.truetype(font_path or "DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()

    for sign in (-1, 1):
        def row(v):
            return round((.5 + sign * (.5 - v)) * (h - 1))
        for val, tone in ((.104, 75), (.114, 42), (.285, 43), (.289, 67)):
            draw.line((0, row(val), w, row(val)), fill=tone, width=1)
        for pos, legend, scale in (
            (.25, "MICHELIN", 21), (.745, "PILOT SPORT", 17),
            (.110, "RADIAL", 9), (.585, "COMPETITION", 9),
        ):
            draw.text((round(w * pos), row(.181)), legend, fill=174, font=font(scale), anchor="mm")
        for i in range(160):
            x0 = round(w * (i + .5) / 160)
            draw.line((x0, row(.300), x0 + 2, row(.305)), fill=47, width=2)
    imprint = np.array(relief.filter(ImageFilter.GaussianBlur(.55)), dtype=np.float32) / 255
    height = imprint * .00031
    # Unburnished mould markings scatter a little more light than the sidewall.
    rubber = materials["rubber"]
    base = np.array(rubber.diffuse_color[:3], dtype=np.float32)
    reflectance = base[None, None, :] * (1 + imprint[:, :, None] * .53)
    srgb = np.uint8(np.clip((1.055 * reflectance ** (1 / 2.4) - .055) * 255, 0, 255))
    color = _texture_node(rubber, Image.fromarray(srgb), "Moulded sidewall rubber", "sRGB")
    shader = rubber.node_tree.nodes.get("Principled BSDF")
    rubber.node_tree.links.new(color.outputs["Color"], shader.inputs["Base Color"])
    # Fine rubber tooling, with circumferential burnishing on the surface of the slick.
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    grain = np.random.default_rng(17).uniform(-1, 1, (h, w)).astype(np.float32)
    height += grain * .000005
    on_crown = np.exp(-((yy / h - .5) / .139) ** 6)
    height += on_crown * .000009 * np.sin(TAU * (yy / 3.5 + .18 * np.sin(TAU * xx / 256)))
    _normal_texture(materials["rubber"], Image.fromarray(_normal_pixels(height, .00048, .00070)), "Slick mould and sidewall")


def _mesh(name, verts, faces, mat, group, uv_faces=None, planar=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    mesh.update()
    _smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    group.objects.link(obj)
    if uv_faces is not None or planar:
        layer = mesh.uv_layers.new(name="Surface")
        for p in mesh.polygons:
            for i, loop in enumerate(p.loop_indices):
                if uv_faces is not None:
                    uv = uv_faces[p.index][i]
                else:
                    xyz = mesh.vertices[mesh.loops[loop].vertex_index].co
                    uv = (xyz.x / .0126, xyz.z / .0126)
                layer.data[loop].uv = uv
    return obj


def _revolve(name, profile, segments, mat, collection, load_radius=None):
    """Revolve a closed meridian. Enclosed rings can use a coarser circumference."""
    verts, faces, uv = [], [], []
    rings = len(profile)
    counts = [segments]*rings if isinstance(segments,int) else segments
    starts = []
    for count,(rad,ax,*_) in zip(counts,profile):
        starts.append(len(verts))
        for j in range(count):
            ang = TAU * j / count
            z = rad * sin(ang)
            if load_radius:
                height = z + load_radius
                w = max(0, min(1, (height - .0024) / .011))
                z = -load_radius + height * w * w * (3 - 2 * w)
            verts.append((rad * cos(ang), ax, z))
    textured = len(profile[0]) > 2
    for i in range(rings):
        k=(i+1)%rings
        here,there=counts[i],counts[k]
        # Adjacent loops tile the full revolution. Coincident meridians make a
        # quad; a surplus subdivision on either ring produces one triangle.
        a=b=0
        while a<here or b<there:
            edge_a=(a+1)*there
            edge_b=(b+1)*here
            corners=[(i,a)]
            if edge_a<=edge_b:
                corners.append((i,a+1))
            if edge_b<=edge_a:
                corners.append((k,b+1))
            corners.append((k,b))
            faces.append(tuple(starts[row]+turn%counts[row] for row,turn in corners))
            if textured:
                uv.append(tuple((turn/counts[row],1. if row==0 and k==0 else profile[row][2])
                                for row,turn in corners))
            a+=edge_a<=edge_b
            b+=edge_b<=edge_a
    return _mesh(name, verts, faces, mat, collection, uv if textured else None)


def _rolled_ring(name, section, n, mat, collection):
    # Surface order runs from inner radius, over the outward face, then toward
    # the inner axial face. _revolve produces outward winding for that order.
    return _revolve(name, section, n, mat, collection)


def _wheel_center(bead, hub_y, rim_y, mat, collection):
    """Closed ten-window SubD casting, with axial dish and a rolled window return."""
    scale = bead / .2286
    # Radius and spoke half-angle give each aperture its generous inside corner,
    # long working flank and tighter outside fillet. Adjacent sectors share vertices.
    section = [
        # radius (m at the standard bead), half-width (degrees), forward sweep (degrees)
        (.0710, 9.0, -1.5), (.0920, 7.8, -1.1),
        (.1100, 5.0, -.4), (.1610, 3.9, 1.7), (.2010, 3.5, 2.3),
        (.2152, 3.9, 1.6), (.2241, 5.3, 1.1), (.2345, 6.0, .6),
    ]
    verts, faces, lookup, edge_roll = [], [], {}, set()
    window_first, window_last = 1, 6
    ncols = 4
    angle_step = TAU / 10

    def vertex(layer, i, sector, col):
        if col == ncols:
            sector, col = (sector + 1) % 10, 0
        key = (layer, i, sector, col)
        if key in lookup:
            return lookup[key]
        rad, spread, sweep = section[i]
        jj = (0, spread, 18, 36 - spread)[col]
        a = sector * angle_step + (jj + sweep) * pi / 180
        u = min(1., max(0., (rad - .077) / (.2286 - .077)))
        dish = u * (.78 + u * (.63 - .41 * u))
        crest = 1. if col == 0 else 0.
        crown = .006 * 16 * u*u * (1-u)*(1-u) * crest
        gauge = .024 - .005*u
        y = hub_y - .009 + (rim_y - hub_y + .009) * dish + crown
        y -= gauge*layer
        idx = len(verts)
        verts.append((rad * scale * cos(a), y, rad * scale * sin(a)))
        lookup[key] = idx
        return idx

    def has_cell(i, col):
        return 0 <= i < len(section) - 1 and not (window_first <= i < window_last and 1 <= col < 3)

    for i in range(len(section) - 1):
        for s in range(10):
            for c in range(ncols):
                if not has_cell(i, c):
                    continue
                corners = ((i, s, c), (i + 1, s, c), (i + 1, s, c + 1), (i, s, c + 1))
                # radial edge crossed with increasing angular coordinate points inward.
                faces.append(tuple(vertex(0, *k) for k in reversed(corners)))
                faces.append(tuple(vertex(1, *k) for k in corners))
                for edge, neighbour in enumerate(((i, (c - 1) % ncols), (i + 1, c),
                                                  (i, (c + 1) % ncols), (i - 1, c))):
                    if has_cell(*neighbour):
                        continue
                    a, b = corners[edge], corners[(edge + 1) % 4]
                    top_a, top_b = vertex(0,*a), vertex(0,*b)
                    bot_a, bot_b = vertex(1,*a), vertex(1,*b)
                    faces.append((top_a,top_b,bot_b,bot_a))
                    edge_roll.add(tuple(sorted((top_a,top_b))))
                    edge_roll.add(tuple(sorted((bot_a,bot_b))))
    obj = _mesh("Ten-spoke laminated wheel centre", verts, faces, mat, collection, planar=True)
    crease = obj.data.attributes.new("crease_edge", 'FLOAT', 'EDGE')
    for edge in obj.data.edges:
        if tuple(sorted(edge.vertices)) in edge_roll:
            crease.data[edge.index].value = .73
    sub = obj.modifiers.new("Forged spoke fillets", 'SUBSURF')
    sub.levels = sub.render_levels = 1
    sub.uv_smooth = 'PRESERVE_BOUNDARIES'
    return obj


def _dimple_ring(hub_radius, face_y, mat, pocket_mat, group):
    """The lit arc on studio plate 004 resolves one socket every twenty degrees."""
    n = 18
    v, f, lookup, pockets = [], [], {}, []
    def add(p):
        k = tuple(round(t, 8) for t in p)
        if k not in lookup:
            lookup[k] = len(v)
            v.append(p)
        return lookup[k]
    ri, ro = .416 * hub_radius, .777 * hub_radius
    rm = (ri + ro) * .5
    for s in range(n):
        a = TAU * s / n
        half = pi / n
        outer = [(ri, -half), (rm, -half), (ro, -half), (ro, 0), (ro, half),
                 (rm, half), (ri, half), (ri, 0)]
        rim = [add((rr * cos(a + aa), face_y, rr * sin(a + aa))) for rr, aa in outer]
        rings = [rim]
        for scale, depth in ((1, 0), (.89, -.0007), (.83, -.0040)):
            row = []
            for rr, aa in outer:
                dx, dz = rr * cos(aa) - rm, rr * sin(aa)
                size = (dx * dx + dz * dz) ** .5
                t = scale * .077 * hub_radius / size
                ux, uz = rm + dx * t, dz * t
                row.append(add((ux * cos(a) - uz * sin(a), face_y + depth,
                                ux * sin(a) + uz * cos(a))))
            rings.append(row)
        for j in range(8):
            k = (j + 1) % 8
            for layer in range(3):
                f.append((rings[layer][j], rings[layer + 1][j], rings[layer + 1][k], rings[layer][k]))
            if j in (2, 3, 6, 7):
                p, q = v[rim[j]], v[rim[k]]
                pback = add((p[0], p[1] - .0054, p[2]))
                qback = add((q[0], q[1] - .0054, q[2]))
                f.append((rim[j], rim[k], qback, pback))
        for indices in ((0, 2, 3, 7), (7, 3, 4, 6)):
            f.append(tuple(add((v[rim[i]][0], face_y - .0054, v[rim[i]][2])) for i in indices))
        pockets.append(len(f))
        f.append(tuple(reversed(rings[-1])))
    obj = _mesh("Socketed centre-lock retainer", v, f, mat, group)
    obj.data.materials.append(pocket_mat)
    for i in pockets:
        obj.data.polygons[i].material_index = 1
        obj.data.polygons[i].use_smooth = False
    return obj


def _caliper(rotor_radius, axial, local_trailing, mat, collection):
    # Two pad housings straddle the vented rotor. A transverse bridge clears its OD.
    verts, faces = [], []
    radial = .923 * rotor_radius
    def lobe(r0, r1, y0, y1, a0, a1):
        base = len(verts)
        stations = ((0,.32),(.045,.16),(.13,0),(.38,0),(.65,0),(.88,0),(.96,.14),(1,.30))
        ring_size = 8
        for t, taper in stations:
            a = local_trailing + (a0 + (a1 - a0) * t) * pi / 180
            ri = r0 + taper * (r1 - r0)
            ro = r1 - .4 * taper * (r1 - r0)
            inset = taper * (y1 - y0) * .48
            lo, hi = y0 + inset, y1 - inset
            # Model the cast edge roll in the profile. The final triangles stay
            # well-conditioned when an instance is transformed in float32.
            fillet = min(.0018, .21 * (ro - ri), .21 * (hi - lo))
            profile = ((ri,lo+fillet),(ri,hi-fillet),(ri+fillet,hi),(ro-fillet,hi),
                       (ro,hi-fillet),(ro,lo+fillet),(ro-fillet,lo),(ri+fillet,lo))
            for rr, yy in profile:
                verts.append((rr * cos(a), yy, rr * sin(a)))
        for i in range(len(stations) - 1):
            here = base + i * ring_size
            next_ring = here + ring_size
            for j in range(ring_size):
                k = (j + 1) % ring_size
                faces.append((here+j, here+k, next_ring+k, next_ring+j))
        for ring_index, first in ((0, True), (len(stations)-1, False)):
            start = base + ring_index * ring_size
            cap = verts[start:start+ring_size]
            center = len(verts)
            verts.append(tuple(sum(p[axis] for p in cap) / ring_size for axis in range(3)))
            for j in range(ring_size):
                k = (j + 1) % ring_size
                ends = (start+k, start+j) if first else (start+j, start+k)
                faces.append((center, *ends))
    lobe(radial-.031,radial+.024,axial+.017,axial+.040,-27,27)
    lobe(radial-.031,radial+.024,axial-.038,axial-.018,-27,27)
    for a0, a1 in ((-24,-11),(-5,5),(12,24)):
        lobe(radial+.017,radial+.029,axial-.022,axial+.024,a0,a1)
    return _mesh("Carbon brake caliper and bridges", verts,
                 [tuple(reversed(face)) for face in faces], mat, collection)


def _pin_geometry(location, direction, section, n):
    # Parametric stepped pin, built along a supplied axis; rounds are real geometry.
    o = Vector(location)
    d = Vector(direction).normalized()
    e1 = d.cross(Vector((1,0,0)))
    if e1.length < .1:
        e1 = d.cross(Vector((0,0,1)))
    e1.normalize()
    e2 = d.cross(e1)
    verts, faces = [], []
    for r, t in section:
        for i in range(n):
            a=TAU*i/n
            verts.append(tuple(o+d*t+r*(cos(a)*e1+sin(a)*e2)))
    faces.append(tuple(reversed(range(n))))
    for j in range(len(section)-1):
        for i in range(n):
            ii=(i+1)%n
            faces.append((j*n+i,j*n+ii,(j+1)*n+ii,(j+1)*n+i))
    faces.append(tuple((len(section)-1)*n+i for i in range(n)))
    return verts, faces


def _axial_pin(name, location, direction, section, mat, collection, n=12):
    vertices, faces = _pin_geometry(location, direction, section, n)
    return _mesh(name, vertices, faces, mat, collection)


def _disc_vents(rotor_radius, y, mat, col):
    v, f = [], []
    for j in range(28):
        ang = TAU*j/28
        base = len(v)
        for rr, alpha in ((.621,0),(.808,.055),(.990,.106)):
            for ww, yy in ((-.013,-.0074),(.013,-.0074),(.013,.0074),(-.013,.0074)):
                a=ang+alpha+ww
                v.append((rr * rotor_radius * cos(a), y + yy, rr * rotor_radius * sin(a)))
        f.append(tuple(base+i for i in (3,2,1,0)))
        for i in range(2):
            for j2 in range(4):
                k=(j2+1)%4
                f.append((base+4*i+j2,base+4*i+k,base+4*(i+1)+k,base+4*(i+1)+j2))
        f.append(tuple(base+8+i for i in range(4)))
    return _mesh("Centrifugal brake cooling vanes",v,[tuple(reversed(face)) for face in f],mat,col)


def _spline_cap(face_y, mat, collection):
    """Closed 24-key axle cap with a recessed centre and a knurled outside ring."""
    sections = ((.0268,.0045,0),(.0317,.0040,.00060),(.0319,-.0006,.00065),(.0306,-.0014,0))
    n = 72
    vertices, faces = [], []
    for r, ax, waviness in sections:
        for j in range(n):
            a = TAU*j/n
            radius = r + waviness*cos(24*a)
            vertices.append((radius*cos(a), face_y+ax, radius*sin(a)))
    for i in range(len(sections)-1):
        for j in range(n):
            k=(j+1)%n
            faces.append((i*n+j,i*n+k,(i+1)*n+k,(i+1)*n+j))
    for i, facing in ((0,1),(len(sections)-1,-1)):
        center=len(vertices)
        vertices.append((0,face_y+sections[i][1],0))
        for j in range(n):
            k=(j+1)%n
            f=(center,i*n+k,i*n+j)
            faces.append(f if facing==1 else tuple(reversed(f)))
    return _mesh('Captive splined axle end',vertices,faces,mat,collection)


def _slick_side(bead, flange, radius, half):
    """Two tangent rational quadratic spans between the bead and flat tread.

    The first span reaches maximum section width with a radial tangent. The
    weighted shoulder then meets the crown with an axial tangent. Each span
    is a clamped, degree-two NURBS with three homogeneous control points.
    """
    height=radius-flange
    start=(-.0017/height,.946)
    bulge=(.492,1.)
    end=(1.,.625)
    side=[(bead-.00015,half-.030,.010),(bead+.0010,half-.0190,.026),
          (flange-.0017,half*start[1],.074)]
    def span(p0,handle,p1,weight,samples):
        for t,v in samples:
            a=(1.-t)**2
            b=2*weight*t*(1.-t)
            c=t*t
            den=a+b+c
            frac=(a*p0[0]+b*handle[0]+c*p1[0])/den
            lateral=(a*p0[1]+b*handle[1]+c*p1[1])/den
            side.append((flange+frac*height,half*lateral,v))
    span(start,(.094,1.),bulge,1.18,((.25,.107),(.68,.170),(1.,.225)))
    span(bulge,(1.,1.),end,1.53,((.33,.297),(.62,.327),(.83,.350),(1.,.386)))
    return side


def _assembly(front, radius, width, hub_y, rotor, rotor_y, materials, collection):
    half = width / 2
    bead = RIM_BEAD_DIAMETER / 2
    flange = RIM_FLANGE_RADIUS
    lip_y = .958 * half
    rim_y = lip_y - (.012 if front else .024)
    spoke_scale = bead / .2286

    # Outside casing, mould parting line, contact band, then inside liner. The
    # stiff low-profile slick has a nearly cylindrical crown and a distinct shoulder.
    outer = _slick_side(bead,flange,radius,half)
    skin = outer + [(radius,0,.5)] + [(r,-y,1-v) for r,y,v in reversed(outer)]
    # A sealed tyre has an air cavity on the inside of the tread, not a cylinder
    # from bead to bead. The liner returns to the opposite compressed bead.
    liner = [(bead+.011,-.830*half,.991), (flange+.032,-.914*half,.992),
             (radius-.015,-.692*half,.993),(radius-.015,.692*half,.996),
             (flange+.032,.914*half,.997),(bead+.011,.830*half,.999)]
    # The outer casing retains its full circumference. The sealed liner
    # has denser rings near the beads and a coarser inner crown.
    liner_counts=[32,16,16,16,16,32]
    _revolve('Michelin competition slick',skin+liner,[88]*len(skin)+liner_counts,materials['rubber'],collection,
             load_radius=radius)

    # Two parallel bead lands, 11.8 mm wide on each side, a drop centre for tyre
    # installation and a returned inner wall. The wheel centre seats inside the lip.
    barrel_profile = [(.2290*spoke_scale,rim_y-.0175),(.2310*spoke_scale,rim_y+.003),
                      (.232*spoke_scale,.969*half),
                      (flange-.0015,.978*half),(flange,.968*half),(flange-.0005,.952*half),
                      (bead,half-.0187),(bead,half-.0305),(bead-.0130,.42*half),
                      (bead-.0130,-.42*half),(bead,-half+.0305),(bead,-half+.0187),
                      (flange,-.962*half),(flange-.0014,-.977*half),
                      (.2090*spoke_scale,-.395*half),
                      (.2090*spoke_scale,.395*half),(.2215*spoke_scale,.699*half)]
    # Keep the bead seats circular and fully checked around both lands.
    # Only the drop centre between them uses the coarser buried rings.
    rim_counts=[68]*6+[34,34,16,16,34,34]+[68]*2+[34,34,28]
    _rolled_ring('Wheel barrel and polished bead',barrel_profile,rim_counts,materials['barrel'],collection)
    _wheel_center(bead,hub_y,rim_y,materials['carbon'],collection)

    # The forging turns down into a real centre cup. Its outer shoulder overlaps
    # the spoke casting's buried land, while the visible inner wall surrounds the nut.
    hub_profile = [(.0375,hub_y-.019),(.0630,hub_y-.0175),
                   (.0684,hub_y-.0130),(.0701,hub_y-.0014),(.0727,hub_y+.0003),
                   (.0755,hub_y-.0005),(.0786,hub_y-.010),
                   (.0770,hub_y-.0285),(.065,hub_y-.038),(.0380,hub_y-.038)]
    _rolled_ring('Deep carbon mounting cup',hub_profile,[28,28,34,34,34,34,34,24,22,22],materials['barrel'],collection)
    ring_y=hub_y+.003
    _rolled_ring('Centre lock shoulder',[(.0305,ring_y+.0005),(.0552,ring_y-.001),
                 (.0562,ring_y-.0027),(.0555,hub_y-.010),
                 (.048,hub_y-.019),(.031,hub_y-.013)],40,materials['cap'],collection)
    _dimple_ring(.0710,ring_y+.0052,materials['machined'],materials['brake'],collection)
    _spline_cap(ring_y+.006,materials['cap'],collection)

    for name, offset in (('Outboard', .0104), ('Inboard', -.0104)):
        y = rotor_y + offset
        section = ((.579,y+.0028,.005),(.597,y+.0048,.025),(.987,y+.0048,.478),
                   (1.,y+.0022,.498),(.996,y-.0048,.522),(.579,y-.0044,.981))
        _rolled_ring(name+' carbon friction ring',
                     [(r*rotor,ax,v) for r,ax,v in section],44,materials['disc'],collection)
    _disc_vents(rotor,rotor_y,materials['brake'],collection)
    _rolled_ring('Brake bell',[(.177*rotor,hub_y-.039),(.219*rotor,hub_y-.038),
                 (.244*rotor,rotor_y+.016),(.552*rotor,rotor_y+.013),(.610*rotor,rotor_y+.010),
                 (.610*rotor,rotor_y+.006),(.537*rotor,rotor_y+.007),(.182*rotor,rotor_y+.007)],
                 [22,22,24,34,36,36,26,22],materials['barrel'],collection)
    bobbins, bobbin_faces = [], []
    for n in range(10):
        angle = TAU*n/10+.18
        surface=(rotor*.573*cos(angle),rotor_y+.011,rotor*.573*sin(angle))
        offset=len(bobbins)
        verts,faces=_pin_geometry(surface,(0,1,0),[(.0053,0),(.0061,.0017),(.0055,.0042)],6)
        bobbins.extend(verts)
        bobbin_faces.extend(tuple(i+offset for i in face) for face in faces)
    _mesh('Floating disc bobbins',bobbins,bobbin_faces,materials['machined'],collection)
    _caliper(rotor,rotor_y,0,materials['brake'],collection)
    valve_radius=flange-.012
    _axial_pin('Tyre valve body',(0,.973*half,-valve_radius),(.08,.35,.933),
               [(.0047,0),(.0047,.0025),(.0030,.0045),(.0029,.0145)],materials['cap'],collection,12)
    _axial_pin('Tyre valve cap',(.0011,.973*half+.0049,-valve_radius+.0133),(.08,.35,.933),
               [(.0036,0),(.0038,.001),(.0037,.0064),(.0030,.0072)],materials['machined'],collection,8)


def build():
    """Create the editable wheel collection without changing the active scene selection."""
    wheels=bpy.data.collections.new("Wheels")
    bpy.context.scene.collection.children.link(wheels)
    materials = {
        "rubber":_material("Vulcanised slick rubber",(.0135,.0144,.0155),0,.57),
        "carbon":_material("Graphite carbon weave",(.026,.028,.032),.25,.235,.32),
        "barrel":_material("Satin graphite barrel",(.035,.038,.044),.39,.245,.30),
        "cap":_material("Anodised charcoal",(.058,.061,.067),.67,.32),
        "machined":_material("Titanium lock hardware",(.049,.052,.058),.79,.29),
        "disc":_material("Carbon–carbon friction material",(.040,.041,.043),.18,.49),
        "brake":_material("Brake housing graphite",(.024,.027,.029),.51,.41),
    }
    _wheel_maps(materials)
    blade=materials['carbon'].copy()
    blade.name="Suspension · satin carbon twill"
    shader=blade.node_tree.nodes.get("Principled BSDF")
    shader.inputs['Metallic'].default_value=.04
    shader.inputs['Roughness'].default_value=.39
    shader.inputs['Coat Weight'].default_value=.11
    materials['blade']=blade
    for name,(x,track,r,width) in AXLES.items():
        pair=bpy.data.collections.new(name+" running gear")
        wheels.children.link(pair)
        front = name == "Front"
        hub_y = .122 if front else .114
        rotor = (.188 if front else .175) * RIM_BEAD_DIAMETER / .4572
        rotor_y = hub_y - .084
        _assembly(front,r,width,hub_y,rotor,rotor_y,materials,pair)
        template=list(pair.objects)
        for side,outboard in (("Right",1),("Left",-1)):
            origin=bpy.data.objects.new(name+" "+side+" spindle",None)
            pair.objects.link(origin)
            origin.empty_display_type="PLAIN_AXES"
            origin.empty_display_size=.09
            origin.location=(x,track*outboard,r)
            origin.rotation_euler.z=pi if outboard < 0 else 0
            for part in template:
                if outboard > 0:
                    instance=part
                else:
                    instance=part.copy()
                    pair.objects.link(instance)
                instance.name=part.data.name+" · "+name+" "+side
                instance.parent=origin
                instance["rb17Role"] = "body" if part.data.name.startswith("Carbon brake caliper") else "wheel"
                instance["rb17Corner"] = name[0] + side[0]
                if outboard < 0 and part.data.name.startswith("Carbon brake caliper"):
                    # Calipers on both sides occupy the same longitudinal station.
                    instance.rotation_euler.y=pi
        suspension.build(name, x, track, r, width, rotor, rotor_y, materials, pair)
    return wheels
