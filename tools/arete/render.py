# Studio pictures of a mesh written by mesh.mjs, with Blender's Cycles.
#   blender -b --factory-startup -P tools/arete/render.py -- MESH.bin OUT_PREFIX --views side,front34 [--mode clay|zebra|real] [--size 1280x720] [--samples 48]
# One picture per view: OUT_PREFIX-VIEW.jpg. A view may also be given as "name=eye|target|lens", points as s,w,h in metres.
# clay: one matt grey; zebra: stripes of light in a mirror skin, which show waves and kinks; real: a material for every zone.
import bpy, sys, math, argparse, time
import numpy as np
from mathutils import Vector

ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--views', default='side'); ap.add_argument('--mode', default='clay')
ap.add_argument('--size', default='1280x720'); ap.add_argument('--samples', type=int, default=48); ap.add_argument('--paint', default='0.62,0.09,0.035'); ap.add_argument('--accent', default='0.02,0.03,0.06')
ap.add_argument('--ortho', type=float, default=0); ap.add_argument('--env', default='studio')
a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
VIEWS = {   # eye, target (s, w, h), focal length in mm on a 36 mm frame
    'side': ((0, 12, .62), (0.05, 0, .58), 85), 'front': ((-12, 0, .9), (0, 0, .58), 120), 'rear': ((12, 0, 1.1), (0, 0, .58), 120),
    'front34': ((-5.6, 4.4, 1.5), (-.15, 0, .50), 50), 'rear34': ((5.8, 4.2, 1.7), (.15, 0, .52), 50), 'top': ((0.05, 0.001, 14), (0.05, 0, 0), 95),
    'low34': ((-4.6, 3.2, .55), (-.4, 0, .5), 40), 'high34': ((-4.4, 3.4, 3.2), (-.1, 0, .45), 45), 'nose': ((-4.2, 1.5, .9), (-1.7, .1, .42), 60), 'tail': ((4.6, 1.6, .95), (1.7, .1, .5), 55),
}
raw = open(a.mesh, 'rb').read(); nv, nt = np.frombuffer(raw, np.uint32, 2); o = 8
P = np.frombuffer(raw, np.float32, nv * 3, o).reshape(-1, 3); o += nv * 12; N = np.frombuffer(raw, np.float32, nv * 3, o).reshape(-1, 3); o += nv * 12
Z = np.frombuffer(raw, np.uint8, nv, o); o += 2 * nv; o += (4 - (2 * nv) % 4) % 4; I = np.frombuffer(raw, np.uint32, nt * 3, o).reshape(-1, 3)
# [s, w, h] -> Blender: x aft, y right (this mirrors the car, so the winding turns too), z up.  Keep handedness by y = -w.
flip = np.array([1, -1, 1], np.float32); P = P * flip; N = N * flip
F = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]); turn = (F * (N[I[:, 0]] + N[I[:, 1]] + N[I[:, 2]])).sum(1) < 0; first = Z[I[:, 0]]
I = np.where(turn[:, None], I[:, ::-1], I)      # every triangle faces the way of its normals

sc = bpy.context.scene
for ob in list(bpy.data.objects): bpy.data.objects.remove(ob)
me = bpy.data.meshes.new('car'); me.vertices.add(nv); me.vertices.foreach_set('co', P.ravel()); me.loops.add(nt * 3); me.loops.foreach_set('vertex_index', I.ravel().astype(np.int32))
me.polygons.add(nt); me.polygons.foreach_set('loop_start', np.arange(0, nt * 3, 3, dtype=np.int32))
zone = first; used = np.unique(zone) if a.mode == 'real' else np.array([0]); slot = np.zeros(256, np.int32); slot[used] = np.arange(len(used))
me.polygons.foreach_set('material_index', slot[zone] if a.mode == 'real' else np.zeros(nt, np.int32)); me.update(calc_edges=True)
me.normals_split_custom_set_from_vertices(N); car = bpy.data.objects.new('car', me); sc.collection.objects.link(car)

def principled(name, color, rough=.4, metal=0., coat=0., trans=0., emit=0., ior=1.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    b.inputs['Coat Weight'].default_value = coat; b.inputs['Coat Roughness'].default_value = .03; b.inputs['Transmission Weight'].default_value = trans; b.inputs['IOR'].default_value = ior
    if emit: b.inputs['Emission Color'].default_value = (*color, 1); b.inputs['Emission Strength'].default_value = emit
    return m
def glass(name, tint):      # thin: no refraction, only tint and reflection
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); out = t.nodes.new('ShaderNodeOutputMaterial'); mixn = t.nodes.new('ShaderNodeMixShader'); f = t.nodes.new('ShaderNodeFresnel'); f.inputs[0].default_value = 1.5
    tr = t.nodes.new('ShaderNodeBsdfTransparent'); tr.inputs[0].default_value = (*tint, 1); g = t.nodes.new('ShaderNodeBsdfGlossy'); g.inputs['Roughness'].default_value = .02
    t.links.new(f.outputs[0], mixn.inputs[0]); t.links.new(tr.outputs[0], mixn.inputs[1]); t.links.new(g.outputs[0], mixn.inputs[2]); t.links.new(mixn.outputs[0], out.inputs[0]); return m
paint = tuple(float(x) for x in a.paint.split(',')); accent = tuple(float(x) for x in a.accent.split(','))
def material(z):
    T = {0: lambda: principled('paint', paint, .38, .25, 1), 1: lambda: principled('accent', accent, .38, .25, 1), 2: lambda: principled('carbon', (.018, .019, .021), .30, 0, .5), 3: lambda: glass('glass', (.42, .46, .47)),
         4: lambda: principled('lamp', (1, .96, .88), .3, emit=6), 5: lambda: principled('tail', (.9, .02, .01), .3, emit=3), 6: lambda: principled('tyre', (.016, .016, .017), .72), 7: lambda: principled('rim', (.05, .05, .055), .3, .8),
         8: lambda: principled('metal', (.09, .09, .1), .35, .8), 9: lambda: principled('disc', (.16, .155, .15), .4, .85), 10: lambda: principled('alloy', (.30, .27, .22), .28, .95), 11: lambda: principled('mirror', (.9, .9, .9), .02, 1),
         12: lambda: principled('trim', (.02, .02, .022), .7), 13: lambda: principled('display', (.05, .16, .3), .2, emit=.6), 14: lambda: principled('shift', (.1, .6, .15), .3, emit=.5), 17: lambda: principled('rain', (.7, .02, .01), .3), 19: lambda: principled('chrome', (.75, .75, .77), .08, 1),
         22: lambda: glass('lens', (.93, .95, .96)), 23: lambda: principled('strap', (.6, .02, .015), .7), 24: lambda: principled('machined', (.62, .62, .64), .25, .95), 26: lambda: principled('suede', (.03, .035, .045), .9), 27: lambda: principled('webbing', (.45, .02, .02), .8),
         28: lambda: principled('blue', (.03, .1, .7), .4), 29: lambda: principled('yellow', (.8, .5, .02), .4), 30: lambda: principled('green', (.03, .5, .1), .4), 31: lambda: principled('cyan', (.05, .5, .6), .4), 32: lambda: principled('red', (.7, .02, .02), .4), 33: lambda: principled('drl', (1, .42, .16), .3, emit=5), 34: lambda: principled('flock', (.012, .012, .012), .95)}
    return T.get(z, lambda: principled('zone%d' % z, (.8, 0, .8), .5))()
if a.mode == 'real':
    for z in used: me.materials.append(material(int(z)))
elif a.mode == 'zebra': me.materials.append(principled('mirror', (.9, .9, .9), .02, 1))
else: me.materials.append(principled('clay', (.42, .42, .43), .5))

fl = bpy.data.meshes.new('floor'); q = 40; fl.from_pydata([(-q, -q, 0), (q, -q, 0), (q, q, 0), (-q, q, 0)], [], [(0, 1, 2, 3)]); fo = bpy.data.objects.new('floor', fl); sc.collection.objects.link(fo)
fl.materials.append(principled('floor', (.12, .12, .125) if a.mode == 'real' else (.3, .3, .3), .35 if a.mode == 'real' else .8))
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; t = w.node_tree; bg = t.nodes['Background']
if a.mode == 'zebra':      # bands of light by height, on both sides
    co = t.nodes.new('ShaderNodeTexCoord'); sep = t.nodes.new('ShaderNodeSeparateXYZ'); t.links.new(co.outputs['Generated'], sep.inputs[0]); m1 = t.nodes.new('ShaderNodeMath'); m1.operation = 'ARCSINE'; t.links.new(sep.outputs[2], m1.inputs[0])
    m2 = t.nodes.new('ShaderNodeMath'); m2.operation = 'MULTIPLY'; m2.inputs[1].default_value = 26; t.links.new(m1.outputs[0], m2.inputs[0]); m3 = t.nodes.new('ShaderNodeMath'); m3.operation = 'SINE'; t.links.new(m2.outputs[0], m3.inputs[0])
    m4 = t.nodes.new('ShaderNodeMath'); m4.operation = 'GREATER_THAN'; m4.inputs[1].default_value = 0; t.links.new(m3.outputs[0], m4.inputs[0]); t.links.new(m4.outputs[0], bg.inputs['Strength'])
else:
    bg.inputs['Color'].default_value = (.75, .85, 1, 1); bg.inputs['Strength'].default_value = .22 if a.mode == 'real' else .35
    def area(loc, rot, sx, sy, power, col=(1, 1, 1)):
        l = bpy.data.lights.new('a', 'AREA'); l.shape = 'RECTANGLE'; l.size = sx; l.size_y = sy; l.energy = power; l.color = col; ob = bpy.data.objects.new('a', l); ob.location = loc; ob.rotation_euler = rot; sc.collection.objects.link(ob)
    k = 1 if a.mode == 'real' else .45
    area((0, 0, 4.6), (0, 0, 0), 7.5, 1.8, 300 * k); area((0, -5.5, 2.6), (math.radians(62), 0, 0), 8, .9, 200 * k); area((0, 5.5, 2.6), (math.radians(-62), 0, 0), 8, .9, 110 * k); area((-7.5, 0, 2.2), (0, math.radians(-72), 0), 1.2, 5, 120 * k, (1, .9, .82)); area((7.5, 0, 2.2), (0, math.radians(72), 0), 1.2, 5, 120 * k, (.85, .92, 1))
r = sc.render; r.engine = 'CYCLES'; W, H = (int(x) for x in a.size.split('x')); r.resolution_x = W; r.resolution_y = H; r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 90
pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'METAL'; pr.get_devices()
for d in pr.devices: d.use = d.type == 'METAL'
sc.cycles.device = 'GPU'; sc.cycles.samples = a.samples; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 6; sc.cycles.transparent_max_bounces = 12; r.use_persistent_data = True
sc.view_settings.view_transform = 'AgX' if a.mode == 'real' else 'Standard'
cd = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', cd); sc.collection.objects.link(cam); sc.camera = cam; cd.clip_end = 100
for v in a.views.split(';' if ';' in a.views else ','):
    if '=' in v: v, spec = v.split('='); e, g, f = spec.split('|'); eye, tgt, lens = tuple(map(float, e.split(','))), tuple(map(float, g.split(','))), float(f)
    else: eye, tgt, lens = VIEWS[v]
    e, g = (Vector((p[0], -p[1], p[2])) for p in (eye, tgt)); cam.location = e; cam.rotation_euler = (g - e).to_track_quat('-Z', 'Y').to_euler(); cd.lens = lens
    if v == 'top': cam.rotation_euler = (0, 0, 0)
    if v in ('side', 'front', 'rear', 'top') and a.ortho: cd.type = 'ORTHO'; cd.ortho_scale = a.ortho
    else: cd.type = 'PERSP'
    t0 = time.time(); r.filepath = f'{a.out}-{v}.jpg'; bpy.ops.render.render(write_still=True); print('RENDERED', v, round(time.time() - t0, 1), 's', flush=True)
