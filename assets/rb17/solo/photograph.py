"""Photograph a built RB17 from a complete studio view or an original-pixel window."""

import argparse
import json
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent


def light(scene, name, position, target, power, length, width):
    lamp = bpy.data.lights.new(name, "AREA")
    lamp.energy = power
    lamp.shape = "RECTANGLE"
    lamp.size = length
    lamp.size_y = width
    obj = bpy.data.objects.new(name, lamp)
    scene.collection.objects.link(obj)
    obj.location = position
    obj.rotation_euler = (
        (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


def studio(scene, ground):
    world = bpy.data.worlds.new("Silver studio")
    world.use_nodes = True
    sky = world.node_tree.nodes.get("Background")
    sky.inputs["Color"].default_value = (0.34, 0.42, 0.57, 1)
    sky.inputs["Strength"].default_value = 0.32
    scene.world = world
    light(scene, "Window", (-2.3, -4.5, 3.4), (-0.1, 0, 0.47), 820, 6.8, 2.6)
    light(scene, "Long white card", (0.85, 3.25, 2.1), (0, 0, 0.48), 820, 7.5, 1.3)
    light(scene, "Ceiling", (0.4, -0.4, 5.1), (0.5, 0, 0.3), 310, 5.7, 2.2)
    light(scene, "Nose card", (-4.6, 0.2, 1.1), (-1.4, 0, 0.36), 180, 2.1, 1.0)
    if ground:
        bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.003))
        plane = bpy.context.object
        plane.name = "Photographic floor"
        mat = bpy.data.materials.new("Studio floor")
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (0.041, 0.062, 0.103, 1)
        shader.inputs["Roughness"].default_value = 0.29
        plane.data.materials.append(mat)


def photograph(model, dest, names, samples, width):
    registry = json.loads((HERE / "photo-cameras.json").read_text())
    bpy.ops.wm.open_mainfile(
        filepath=str(model.resolve()), load_ui=False, use_scripts=False
    )
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.max_bounces = 7
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 3
    studio(scene, True)
    camera = bpy.data.objects.new("Studio camera", bpy.data.cameras.new("Studio lens"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        window = name in registry["windows"]
        view, rect = registry["windows"][name] if window else (name, None)
        c = registry["cameras"][view]
        if rect is None:
            rect = [0, 0, *c["native"]]
        x, y, X, Y = rect
        w, h = X - x, Y - y
        mat = Matrix(c["cameraToWorld"]).to_4x4()
        mat.translation = Vector(c["location"])
        camera.matrix_world = mat
        lens = camera.data
        lens.sensor_fit = "HORIZONTAL"
        lens.sensor_width = 36.0
        lens.lens = c["focalPixels"] * 36 / w
        lens.shift_x = (w / 2 - c["principalPoint"][0] + x) / w
        lens.shift_y = (c["principalPoint"][1] - y - h / 2) / w
        lens.clip_end = 300
        lens.clip_start = 0.05
        scene.render.resolution_x = w if window else width
        scene.render.resolution_y = h if window else round(h * width / w)
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.filepath = str((dest / (name + ".png")).resolve())
        bpy.ops.render.render(write_still=True)


def comparison_sheets(dest, names, originals):
    from PIL import Image, ImageDraw

    registry = json.loads((HERE / "photo-cameras.json").read_text())
    manifest = json.loads((HERE / "reference-sources.json").read_text())
    by_file = {Path(record["path"]).name: record for record in manifest["sources"]}
    for name in names:
        if name not in registry["windows"]:
            continue
        view, box = registry["windows"][name]
        cam = registry["cameras"][view]
        photo = by_file[cam["photo"]]
        path = originals / photo["path"]
        # These specific publisher exposures are up to 15000 px wide. Check
        # their recorded dimensions before decoding at their original pitch.
        Image.MAX_IMAGE_PIXELS = 155_000_000
        with Image.open(path) as im:
            if list(im.size) != cam["native"]:
                raise ValueError(f"Unexpected dimensions for {path}")
            left = im.crop(box).convert("RGB")
        with Image.open(dest / (name + ".png")) as right:
            if left.size != right.size:
                raise ValueError("A native comparison requires equal pixel pitch")
            w, h = left.size
            out = Image.new("RGB", (2 * w + 8, h + 44), "#20303c")
            draw = ImageDraw.Draw(out)
            draw.text(
                (12, 14),
                f"Publisher original   {cam['photo']}   ({box[0]}, {box[1]})",
                fill="white",
            )
            draw.text(
                (w + 20, 14),
                "R57   /   same camera and native pixel pitch",
                fill="white",
            )
            out.paste(left, (0, 44))
            out.paste(right, (w + 8, 44))
            out.save(dest / (name + "-comparison.png"))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("model", type=Path)
    a.add_argument("destination", type=Path)
    a.add_argument("views", nargs="+")
    a.add_argument("--samples", type=int, default=32)
    a.add_argument("--width", type=int, default=1800)
    a.add_argument(
        "--originals",
        type=Path,
        help="Folder containing the downloaded references/ directory. Create full-pitch comparison sheets for named windows.",
    )
    args = a.parse_args()
    photograph(args.model, args.destination, args.views, args.samples, args.width)
    if args.originals:
        comparison_sheets(args.destination, args.views, args.originals)
