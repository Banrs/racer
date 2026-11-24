"""Fast high-resolution Blender Cycles + surface-flow review renderer for RB17."""
import argparse
import json
import sys
from pathlib import Path
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
import studio


def setup_cycles(scene, samples=32, width=1920, height=1080, denoise=True):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.adaptive_min_samples = 8
    scene.cycles.use_denoising = denoise
    if denoise:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.sample_clamp_indirect = 6.0
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def make_zebra_material():
    mat = bpy.data.materials.new("Review • Zebra Reflection Stripes")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    # Reflection vector dot vertical stripes in camera/world space
    # Use Incoming & Normal -> Reflect
    refl = nt.nodes.new("ShaderNodeVectorMath")
    refl.operation = "REFLECT"
    neg = nt.nodes.new("ShaderNodeVectorMath")
    neg.operation = "SCALE"
    neg.inputs["Scale"].default_value = -1.0
    nt.links.new(geo.outputs["Incoming"], neg.inputs[0])
    nt.links.new(neg.outputs[0], refl.inputs[0])
    nt.links.new(geo.outputs["Normal"], refl.inputs[1])

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(refl.outputs[0], sep.inputs[0])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 32.0
    nt.links.new(sep.outputs["Z"], mul.inputs[0])
    sin_n = nt.nodes.new("ShaderNodeMath")
    sin_n.operation = "SINE"
    nt.links.new(mul.outputs[0], sin_n.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.45
    ramp.color_ramp.elements[0].color = (0.04, 0.05, 0.07, 1.0)
    ramp.color_ramp.elements[1].position = 0.55
    ramp.color_ramp.elements[1].color = (0.92, 0.95, 1.0, 1.0)
    nt.links.new(sin_n.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], emit.inputs["Color"])
    nt.links.new(emit.outputs[0], out.inputs["Surface"])
    return mat


def render_matched(glb_path, out_dir, views, width=1920, height=1080, samples=28, alpha_mask=False, zebra=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path), import_pack_images=True)
    car_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    scene = studio.scene_setup()
    setup_cycles(scene, samples=samples, width=width, height=height, denoise=not zebra)
    scene.render.use_persistent_data = True

    if zebra:
        zmat = make_zebra_material()
        for o in car_objs:
            o.data.materials.clear()
            o.data.materials.append(zmat)
        for o in list(bpy.context.scene.objects):
            if o.name.startswith("Studio"):
                o.hide_render = True
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        scene.cycles.samples = 8
    elif alpha_mask:
        for o in list(bpy.context.scene.objects):
            if o.name.startswith("Studio"):
                o.hide_render = True
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"

    for key in views:
        studio.configure_camera(key, width / height)
        suffix = "_zebra" if zebra else ("_mask" if alpha_mask else "")
        dst = out_dir / f"{key}{suffix}.png"
        scene.render.filepath = str(dst)
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED {key}{suffix} {width}x{height} -> {dst}", flush=True)


def render_crop_native(glb_path, out_dir, view, norm_box, samples=32, scale=1.0):
    """Render an exact sub-region at native (or scaled) Top Gear photograph resolution.
    norm_box = (x0, y0, x1, y1) in [0,1] from top-left (image coordinates).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path), import_pack_images=True)
    scene = studio.scene_setup()
    W, H = studio.CAMERAS["views"][view]["originalPixels"]
    W = round(W * scale)
    H = round(H * scale)
    setup_cycles(scene, samples=samples, width=W, height=H, denoise=True)
    studio.configure_camera(view, W / H)
    x0, y0, x1, y1 = norm_box
    scene.render.use_border = True
    scene.render.use_crop_to_border = True
    scene.render.border_min_x = x0
    scene.render.border_max_x = x1
    scene.render.border_min_y = 1.0 - y1
    scene.render.border_max_y = 1.0 - y0
    dst = out_dir / f"{view}_crop.png"
    scene.render.filepath = str(dst)
    bpy.ops.render.render(write_still=True)
    print(f"CROP {view} {W}x{H} box={norm_box} -> {dst}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("glb", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--views", nargs="+", default=["profile", "hero", "front", "top", "detail", "rear", "tail"])
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--mask", action="store_true")
    p.add_argument("--zebra", action="store_true")
    p.add_argument("--crop", nargs=5, metavar=("VIEW", "X0", "Y0", "X1", "Y1"))
    p.add_argument("--crop-scale", type=float, default=0.5)
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.crop:
        v = args.crop[0]
        box = tuple(float(c) for c in args.crop[1:])
        render_crop_native(args.glb.resolve(), args.out.resolve(), v, box, samples=args.samples, scale=args.crop_scale)
    else:
        render_matched(args.glb.resolve(), args.out.resolve(), args.views,
                       width=args.width, height=args.height, samples=args.samples,
                       alpha_mask=args.mask, zebra=args.zebra)
