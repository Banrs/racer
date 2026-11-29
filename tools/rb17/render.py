"""QA renders of the procedural RB17 against the Top Gear studio photographs.

usage (venv python with bpy, see assets/rb17/solo/requirements.txt):
    python tools/rb17/render.py [--dump DIR] [--out DIR] [--views a,b|set] [--width 1200]
                                [--samples 48] [--hide wheels,cockpit] [--panels photo,studio,...]
                                [--blend FILE] [--list]

Reads the buffers written by tools/rb17/dump.mjs and renders each view of tools/rb17/views.py as
panels at one pixel pitch: the photo crop, the model outline on the photo, a studio silver render,
clay shading and zebra stripes. Views through a calibrated photo camera use the camera location
scaled by 3.150 / 3.185 (the cameras were fitted to the 3.185 m model, the car is 3.150 m).
"""

import argparse
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import bpy
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "assets" / "rb17" / "solo" / "tools"))
sys.path.insert(0, str(HERE))

import passes  # noqa: E402
import refview  # noqa: E402
from cameras import Camera  # noqa: E402
from views import SETS, VIEWS  # noqa: E402

CAMERA_SCALE = 3.150 / 3.185
Image.MAX_IMAGE_PIXELS = 200_000_000

# zone id: (name, principled settings)
ZONES = {
    0: ("PAINT", dict(base=(0.52, 0.54, 0.58), metallic=1.0, rough=0.34, coat=1.0, coat_rough=0.06)),
    1: ("ACCENT", dict(base=(0.02, 0.04, 0.12), metallic=0.3, rough=0.30, coat=1.0, coat_rough=0.05)),
    2: ("CARBON", dict(base=(0.010, 0.011, 0.013), metallic=0.0, rough=0.45, coat=0.25, coat_rough=0.15)),
    3: ("GLASS", dict(base=(0.002, 0.003, 0.005), metallic=0.0, rough=0.04, specular=0.03)),
    4: ("HEADLIGHT", dict(base=(1, 1, 1), emit=(1.0, 0.97, 0.92), strength=6.0)),
    5: ("TAILLIGHT", dict(base=(1, 0, 0), emit=(1.0, 0.03, 0.02), strength=5.0)),
    6: ("TYRE", dict(base=(0.012, 0.012, 0.013), metallic=0.0, rough=0.80)),
    7: ("RIM", dict(base=(0.05, 0.05, 0.055), metallic=1.0, rough=0.35)),
    8: ("METAL", dict(base=(0.06, 0.06, 0.065), metallic=1.0, rough=0.40)),
    9: ("DISC", dict(base=(0.05, 0.05, 0.05), metallic=0.2, rough=0.55)),
    10: ("ALLOY", dict(base=(0.03, 0.03, 0.034), metallic=1.0, rough=0.42)),
    12: ("TRIM", dict(base=(0.012, 0.012, 0.013), metallic=0.0, rough=0.75)),
    13: ("DISPLAY", dict(base=(0, 0, 0), emit=(0.25, 0.45, 1.0), strength=1.5)),
    14: ("SHIFTLED", dict(base=(0, 0, 0), emit=(0.1, 1.0, 0.2), strength=2.0)),
    15: ("TEX", dict(base=(0.2, 0.2, 0.2), metallic=0.0, rough=0.5)),
    16: ("TEXMETAL", dict(base=(0.2, 0.2, 0.2), metallic=1.0, rough=0.4)),
    17: ("RAINLIGHT", dict(base=(1, 0, 0), emit=(1.0, 0.02, 0.02), strength=6.0)),
    18: ("STATUSLED", dict(base=(0, 1, 0), emit=(0.1, 1.0, 0.2), strength=3.0)),
    19: ("CHROME", dict(base=(0.9, 0.9, 0.9), metallic=1.0, rough=0.06)),
    20: ("HELMET", dict(base=(0.6, 0.6, 0.6), metallic=0.0, rough=0.3, coat=1.0)),
    21: ("MIRRORLIGHT", dict(base=(1, 0.3, 0), emit=(1.0, 0.32, 0.015), strength=3.0)),
    22: ("LENS", dict(base=(0.985, 0.994, 1.0), rough=0.025, transmission=1.0, ior=1.49)),
    23: ("TOWSTRAP", dict(base=(0.46, 0.013, 0.009), rough=0.77)),
    24: ("MACHINED", dict(base=(0.72, 0.74, 0.76), metallic=1.0, rough=0.31)),
}
ZONE_FLAT = {
    0: (200, 204, 212), 1: (40, 70, 160), 2: (52, 54, 60), 3: (30, 90, 120), 4: (255, 255, 160), 5: (255, 40, 40),
    6: (20, 20, 20), 7: (120, 110, 90), 8: (110, 120, 140), 9: (160, 90, 40), 10: (90, 90, 100), 12: (70, 50, 80),
    13: (60, 120, 255), 14: (60, 255, 90), 17: (255, 0, 90), 19: (240, 240, 255),
}


class FreeCamera:
    """A camera placed by eye and target, with the interface of cameras.Camera."""

    def __init__(self, name, eye, target, fov=30.0, size=(1920, 1080), up=(0.0, 0.0, 1.0)):
        self.name = name
        self.photo = None
        self.size = tuple(size)
        eye = np.asarray(eye, float)
        back = eye - np.asarray(target, float)
        back /= np.linalg.norm(back)
        right = np.cross(np.asarray(up, float), back)
        right /= np.linalg.norm(right)
        self.R = np.stack([right, np.cross(back, right), back], axis=1)
        self.C = eye
        self.f = (size[0] / 2) / np.tan(np.radians(fov) / 2)
        self.c = np.array([size[0] / 2, size[1] / 2], float)


def view_camera(name):
    spec = VIEWS[name]
    if "cam" in spec:
        cam = Camera(spec["cam"])
        cam.C = cam.C * CAMERA_SCALE
        rect = spec.get("rect") or [0, 0, *cam.size]
        return cam, list(rect)
    cam = FreeCamera(name, spec["eye"], spec["target"], spec.get("fov", 30.0), spec.get("size", (1920, 1080)),
                     spec.get("up", (0.0, 0.0, 1.0)))
    return cam, [0, 0, *cam.size]


def material(zone, laminated=False):
    name, s = ZONES.get(zone, (f"zone{zone}", dict(base=(1, 0, 1), rough=0.5)))
    if laminated:
        name, s = "CANOPY_GLAZING", dict(base=(0.80, 0.85, 0.88), rough=0.028, transmission=1.0, ior=1.52)
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes"):
        try:
            mat.use_nodes = True
        except Exception:
            pass
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    put = lambda key, value: bsdf.inputs[key].__setattr__("default_value", value)
    put("Base Color", (*s["base"], 1.0))
    put("Metallic", s.get("metallic", 0.0))
    put("Roughness", s.get("rough", 0.5))
    if "specular" in s:
        put("Specular IOR Level", s["specular"])
    if "transmission" in s:
        put("Transmission Weight", s["transmission"])
        put("IOR", s["ior"])
    if "coat" in s:
        put("Coat Weight", s["coat"])
        put("Coat Roughness", s.get("coat_rough", 0.03))
    if "emit" in s:
        put("Emission Color", (*s["emit"], 1.0))
        put("Emission Strength", s["strength"])
    return mat


def load_dump(folder, scene, hide=()):
    meta = json.loads((folder / "mesh.json").read_text())
    blob = (folder / "mesh.bin").read_bytes()
    total = 0
    for o in meta["objects"]:
        if any(o["name"].startswith(h) or (h == "wheels4" and o["kind"] == "wheel") for h in hide):
            continue
        nv, nt = o["vertices"], o["triangles"]
        pos = np.frombuffer(blob, np.float32, nv * 3, o["positions"])
        nrm = np.frombuffer(blob, np.float32, nv * 3, o["normals"]).reshape(-1, 3)
        idx = np.frombuffer(blob, np.uint32, nt * 3, o["indices"]).astype(np.int32)
        zones = np.frombuffer(blob, np.uint8, nv, o["zones"])
        me = bpy.data.meshes.new(o["name"])
        me.vertices.add(nv)
        me.vertices.foreach_set("co", pos)
        me.loops.add(nt * 3)
        me.loops.foreach_set("vertex_index", idx)
        me.polygons.add(nt)
        me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
        tri_zone = zones[idx[0::3]]
        used = sorted(set(tri_zone.tolist()))
        slot = np.zeros(256, np.int32)
        for k, z in enumerate(used):
            me.materials.append(material(z, laminated=(o.get("kind") == "glazing" and z == 3)))
            slot[z] = k
        me.polygons.foreach_set("material_index", slot[tri_zone])
        me.polygons.foreach_set("use_smooth", np.ones(nt, bool))
        me.update(calc_edges=True)
        me.normals_split_custom_set_from_vertices(nrm.tolist())
        zone_attr = me.attributes.new("zone", "INT", "FACE")
        zone_attr.data.foreach_set("value", tri_zone.astype(np.int32))
        obj = bpy.data.objects.new(o["name"], me)
        scene.collection.objects.link(obj)
        total += nt
    return total


def load_glb(path, scene, scale):
    """The earlier Blender-built car (assets/rb17/solo/model/rb17-r57.glb), scaled to the 3.150 m wheelbase."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    total = 0
    for obj in set(bpy.data.objects) - before:
        if obj.parent is None:
            obj.matrix_world = Matrix.Scale(scale, 4) @ obj.matrix_world
        if obj.type == "MESH":
            total += sum(len(p.vertices) - 2 for p in obj.data.polygons)
    return total


def quad(name, centre, u, v, mat, scene):
    c, u, v = (np.asarray(x, float) for x in (centre, u, v))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(c - u - v), tuple(c + u - v), tuple(c + u + v), tuple(c - u + v)], [], [(0, 1, 2, 3)])
    me.materials.append(mat)
    obj = bpy.data.objects.new(name, me)
    scene.collection.objects.link(obj)
    return obj


def emitter(name, strength, colour=(1.0, 1.0, 1.0)):
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    em = tree.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*colour, 1.0)
    em.inputs["Strength"].default_value = strength
    tree.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


def build_studio(scene):
    """A photo studio: glossy dark floor, large softboxes that only show in reflections."""
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    # The camera sees a plain backdrop; reflections see a soft cove, bright at the horizon and dimmer overhead.
    tree = world.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputWorld")
    backdrop = tree.nodes.new("ShaderNodeBackground")
    backdrop.inputs[0].default_value = (0.085, 0.10, 0.135, 1.0)
    cove = tree.nodes.new("ShaderNodeBackground")
    coord = tree.nodes.new("ShaderNodeTexCoord")
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.66, 0.72, 0.84, 1.0)
    ramp.color_ramp.elements[1].position = 0.60
    ramp.color_ramp.elements[1].color = (0.17, 0.20, 0.26, 1.0)
    path = tree.nodes.new("ShaderNodeLightPath")
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(coord.outputs["Generated"], split.inputs[0])
    tree.links.new(split.outputs["Z"], ramp.inputs[0])
    tree.links.new(ramp.outputs["Color"], cove.inputs[0])
    tree.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    tree.links.new(cove.outputs[0], mix.inputs[1])
    tree.links.new(backdrop.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    rig = []
    floor = bpy.data.materials.new("Studio floor")
    try:
        floor.use_nodes = True
    except Exception:
        pass
    bsdf = next(n for n in floor.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.012, 0.014, 0.02, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.22
    rig.append(quad("Studio floor", (0, 0, 0), (60, 0, 0), (0, 60, 0), floor, scene))
    boxes = [
        ("Softbox top", (0.0, 0.0, 5.2), (4.6, 0, 0), (0, 2.6, 0), 1.7),
        ("Softbox left", (0.0, -6.0, 2.2), (6.5, 0, 0), (0, 0.6, 1.7), 2.4),
        ("Softbox right", (0.0, 6.0, 2.2), (6.5, 0, 0), (0, -0.6, 1.7), 2.4),
        ("Softbox front", (-8.5, 0.0, 2.6), (0, 4.5, 0), (0.6, 0, 1.7), 1.6),
        ("Softbox rear", (8.5, 0.0, 2.6), (0, 4.5, 0), (-0.6, 0, 1.7), 1.6),
    ]
    for name, c, u, v, strength in boxes:
        obj = quad(name, c, u, v, emitter(name, strength, (0.93, 0.96, 1.0)), scene)
        obj.visible_camera = False
        rig.append(obj)
    return rig


def diffuser_lights(scene):
    """Soft, low raking light across the physical carbon tunnel and its free edges."""
    fixtures = []
    for name, position, target, size, power in [
        ("Rear key", (4.5, -1.4, 0.68), (1.95, 0.0, 0.30), (1.8, 0.65), 540),
        ("Tunnel fill", (3.7, 0.60, 0.12), (1.55, -0.12, 0.28), (1.4, 0.16), 180),
        ("Exit rim", (2.9, 1.85, 1.12), (2.05, 0.1, 0.30), (1.1, 0.5), 240),
    ]:
        data = bpy.data.lights.new(name, "AREA")
        data.shape, data.size, data.size_y, data.energy = "RECTANGLE", *size, power
        lamp = bpy.data.objects.new(name, data)
        scene.collection.objects.link(lamp)
        lamp.location = position
        lamp.rotation_euler = (Vector(target) - Vector(position)).to_track_quat("-Z", "Y").to_euler()
        fixtures.append(lamp)
    return fixtures


def softlight_world():
    """A broad overhead source and two strip reflections for reading the whole body."""
    world = bpy.data.worlds.new("Bodywork studio")
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    direction = tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    energy = tree.nodes.new("ShaderNodeValue").outputs[0]
    energy.default_value = .10
    for axis, exponent, strength in [
        ((-.25, -.68, .69), 5, 2.8), ((.48, .76, .43), 14, 3.5),
        ((-.90, .23, .37), 8, 1.30), ((.86, -.37, .34), 8, 1.50),
    ]:
        dot = tree.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        dot.inputs[1].default_value = Vector(axis).normalized()
        tree.links.new(direction, dot.inputs[0])
        positive = tree.nodes.new("ShaderNodeMath")
        positive.operation, positive.inputs[1].default_value = "MAXIMUM", 0
        tree.links.new(dot.outputs["Value"], positive.inputs[0])
        power = tree.nodes.new("ShaderNodeMath")
        power.operation, power.inputs[1].default_value = "POWER", exponent
        tree.links.new(positive.outputs[0], power.inputs[0])
        add = tree.nodes.new("ShaderNodeMath")
        add.operation, add.inputs[1].default_value = "MULTIPLY_ADD", strength
        tree.links.new(power.outputs[0], add.inputs[0])
        tree.links.new(energy, add.inputs[2])
        energy = add.outputs[0]
    light = tree.nodes.new("ShaderNodeBackground")
    light.inputs[0].default_value = (.77, .85, 1, 1)
    tree.links.new(energy, light.inputs["Strength"])
    background = tree.nodes.new("ShaderNodeBackground")
    background.inputs[0].default_value = (.075, .105, .16, 1)
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(tree.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
    tree.links.new(light.outputs[0], mix.inputs[1])
    tree.links.new(background.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes.new("ShaderNodeOutputWorld").inputs["Surface"])
    return world


def use_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
            found = False
            for d in prefs.devices:
                d.use = d.type == kind
                found |= d.use
            if found:
                scene.cycles.device = "GPU"
                return kind
        except Exception:
            continue
    scene.cycles.device = "CPU"
    return "CPU"


def studio_render(scene, cam, rect, scale, samples, device, inspection=False):
    passes.aim(scene, cam, rect, scale)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU" if device != "CPU" else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    scene.cycles.filter_width = 1.5
    scene.render.film_transparent = False
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    # The photographs are punchy: bright paint, near-black glass and carbon. AgX flattens that; the plain
    # transform with a contrast look is closer.
    scene.view_settings.view_transform = "AgX" if inspection else "Standard"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast" if inspection else "Medium High Contrast"
    except TypeError:
        pass
    scene.view_settings.exposure = -0.55
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "studio.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        return Image.open(path).convert("RGB").copy()


def to_image(array):
    a = np.asarray(array)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return Image.fromarray(np.clip(a * 255.0, 0, 255).astype(np.uint8))


def font(size):
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def label(image, text):
    draw = ImageDraw.Draw(image)
    f = font(max(14, image.size[0] // 60))
    box = draw.textbbox((8, 6), text, font=f)
    draw.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=(0, 0, 0))
    draw.text((8, 6), text, fill=(255, 235, 120), font=f)
    return image


def grid_sheet(images, columns, pad=6):
    w, h = images[0].size
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * w + (columns - 1) * pad, rows * h + (rows - 1) * pad), (24, 28, 36))
    for i, im in enumerate(images):
        sheet.paste(im, ((i % columns) * (w + pad), (i // columns) * (h + pad)))
    return sheet


def render_view(scene, rig, name, args, device, out):
    cam, rect = view_camera(name)
    scale = args.width / (rect[2] - rect[0])
    want = args.panels
    panels = {}
    geo = None
    if {"clay", "zebra", "outline", "zones"} & set(want):
        for obj in rig:
            obj.hide_render = True
        geo = passes.render(scene, cam, rect, scale)
        for obj in rig:
            obj.hide_render = False
    size = None
    if geo is not None:
        size = (geo["hit"].shape[1], geo["hit"].shape[0])
        if "clay" in want:
            panels["clay"] = to_image(passes.shade(geo))
        if "zebra" in want:
            stripes = VIEWS[name].get("stripes", 14.0)
            panels["zebra"] = to_image(passes.zebra(geo, cam, stripes, VIEWS[name].get("zebraAxis", (1.0, 0.0, 0.0))))
    if "studio" in want:
        panels["studio"] = studio_render(scene, cam, rect, scale, args.samples, device)
        size = size or panels["studio"].size
    if "softlight" in want:
        old = scene.world
        scene.world = softlight_world()
        cards = [obj for obj in rig if obj.name.startswith("Softbox")]
        for obj in cards:
            obj.hide_render = True
        try:
            panels["softlight"] = studio_render(scene, cam, rect, scale, args.samples, device, inspection=True)
            size = size or panels["softlight"].size
        finally:
            work = scene.world
            scene.world = old
            bpy.data.worlds.remove(work)
            for obj in cards:
                obj.hide_render = False
    if "inspection" in want:
        fixtures = diffuser_lights(scene)
        try:
            panels["inspection"] = studio_render(scene, cam, rect, scale, args.samples, device, inspection=True)
            size = size or panels["inspection"].size
        finally:
            for lamp in fixtures:
                data = lamp.data
                bpy.data.objects.remove(lamp, do_unlink=True)
                bpy.data.lights.remove(data)
    if cam.photo:
        photo = refview.crop(cam.photo, rect, 1.0)
        photo = photo.resize(size, Image.LANCZOS)
        if "photo" in want:
            panels["photo"] = photo
        if "outline" in want and geo is not None:
            edge = passes.outlines(geo)
            over = np.asarray(photo).copy()
            over[edge] = (255, 40, 200)
            panels["outline"] = Image.fromarray(over)
    order = [p for p in ("photo", "studio", "softlight", "inspection", "outline", "clay", "zebra") if p in panels]
    for key in order:
        panels[key].save(out / f"{name}__{key}.jpg", quality=92)
    tiles = [label(panels[key].copy(), f"{name} | {key}") for key in order]
    columns = 2 if len(tiles) > 1 else 1
    sheet = grid_sheet(tiles, columns)
    limit = args.sheet
    if sheet.size[0] > limit:
        sheet = sheet.resize((limit, round(sheet.size[1] * limit / sheet.size[0])), Image.LANCZOS)
    sheet.save(out / f"{name}.jpg", quality=90)
    return order


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--dump", type=Path, default=HERE / "out" / "dump")
    cli.add_argument("--out", type=Path, default=HERE / "out" / "render")
    cli.add_argument("--views", default="cp1")
    cli.add_argument("--width", type=int, default=1200, help="panel width in pixels")
    cli.add_argument("--sheet", type=int, default=2000, help="largest sheet width in pixels")
    cli.add_argument("--samples", type=int, default=48)
    cli.add_argument("--hide", default="", help="object name prefixes to leave out (wheels4 = the four wheels)")
    cli.add_argument("--panels", default="photo,studio,outline,clay,zebra")
    cli.add_argument("--blend", type=Path, help="also save the scene as a .blend")
    cli.add_argument("--glb", type=Path, help="render this GLB (the R57 car) instead of the dump")
    cli.add_argument("--list", action="store_true")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if args.list:
        for key, spec in VIEWS.items():
            print(key, spec)
        print("sets:", SETS)
        return
    names = []
    for token in args.views.split(","):
        names += SETS.get(token, [token])
    args.panels = args.panels.split(",")
    args.out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    t0 = time.time()
    if args.glb:
        triangles = load_glb(args.glb, scene, CAMERA_SCALE)
    else:
        triangles = load_dump(args.dump, scene, [h for h in args.hide.split(",") if h])
    rig = build_studio(scene)
    device = use_gpu(scene)
    print(f"loaded {triangles:,} triangles in {time.time() - t0:.1f} s, rendering on {device}", flush=True)
    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))
    for name in names:
        t = time.time()
        order = render_view(scene, rig, name, args, device, args.out)
        print(f"{name}: {', '.join(order)} in {time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
