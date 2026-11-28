"""Build the standalone final-design RB17 from shared 3D formers and editable quad topology."""

import argparse
import json
from pathlib import Path
import struct
import sys

import bpy
import bmesh
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fender_surface import Fender, install as form_front_fenders
from wheel_forms import liners
import floor_form
import lighting
import greenhouse
import installed
import sidepod_form
import rear_form
import finishes
import nose_form
import formed_openings
import engine_cover_seat
from clamshell_die import Clamshell


def read(path):
    return json.loads(path.read_text())


def revolve(obj, spec):
    segments = spec["segments"]
    p = np.array(spec["radiusAndAxialMetres"])
    phi = np.arange(segments) * 2 * np.pi / segments
    vertices = np.stack(
        (
            p[:, 0, None] * np.cos(phi),
            np.broadcast_to(p[:, 1, None], (len(p), segments)),
            p[:, 0, None] * np.sin(phi),
        ),
        axis=-1,
    ).reshape(-1, 3)
    road = spec["roadHeightM"]
    if road is not None:
        transform = np.asarray(obj.matrix_world)
        h = vertices @ transform[2, :3] + transform[2, 3] - road
        blend = spec["contactBlendMM"] * 0.001
        t = np.clip(h / blend, 0.0, 1.0)
        footprint = blend * t**3 * (6.0 - 8.0 * t + 3.0 * t * t)
        vertices[:, 2] += (np.where(h < blend, footprint, h) - h) / transform[2, 2]
    grid = np.arange(len(vertices)).reshape(len(p), segments)
    faces = np.stack(
        (
            grid,
            np.roll(grid, -1, axis=1),
            np.roll(np.roll(grid, -1, axis=0), -1, axis=1),
            np.roll(grid, -1, axis=0),
        ),
        axis=-1,
    ).reshape(-1, 4)
    mesh = bpy.data.meshes.new(obj.data.name + " · revolved")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.materials.append(obj.data.materials[0])
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.update()
    return mesh


def wheels():
    forms = read(HERE / "wheel-sections.json")
    objects = list(bpy.context.scene.objects)
    for key, spec in forms.items():
        axle = "Front" if key.startswith("front") else "Rear"
        prefix = (
            "Michelin competition slick"
            if key.endswith("Tyre")
            else "Wheel barrel and polished bead"
        )
        pair = sorted(
            (o for o in objects if o.name.startswith(prefix) and axle in o.name),
            key=lambda o: o.name,
        )
        if len(pair) != 2 or pair[0].data != pair[1].data:
            raise ValueError(f"Expected two installed instances of {key}")
        old = pair[0].data
        mesh = revolve(pair[0], spec)
        for obj in pair:
            obj.data = mesh
            obj["rb17RevolutionSegments"] = spec["segments"]
        if not old.users:
            bpy.data.meshes.remove(old)


def assembled_triangles():
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    total = {}
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            mesh = obj.evaluated_get(graph).data
            mesh.calc_loop_triangles()
            total[obj.name] = len(mesh.loop_triangles)
    return total


def glb_count(path):
    with path.open("rb") as stream:
        magic, version, size, count, kind = struct.unpack("<4sIIII", stream.read(20))
        if (
            magic != b"glTF"
            or version != 2
            or kind != 0x4E4F534A
            or size != path.stat().st_size
        ):
            raise ValueError("Incomplete GLB")
        doc = json.loads(stream.read(count))

    def triangles(mesh):
        total = 0
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                raise ValueError("Unexpected runtime primitive")
            accessor = (
                prim["indices"] if "indices" in prim else prim["attributes"]["POSITION"]
            )
            indices = doc["accessors"][accessor]["count"]
            if indices % 3:
                raise ValueError("Incomplete triangle")
            total += indices // 3
        return total

    meshes = [triangles(m) for m in doc["meshes"]]
    return sum(meshes[node["mesh"]] for node in doc["nodes"] if "mesh" in node), sum(
        meshes
    )


def build(output, glb, counts):
    blueprint = HERE / "package"
    bpy.ops.wm.open_mainfile(
        filepath=str(blueprint / "body-moulds.blend"), load_ui=False, use_scripts=False
    )
    for obj in bpy.context.scene.objects:
        for modifier in obj.modifiers:
            if modifier.type == "SUBSURF":
                modifier.levels = modifier.render_levels = min(2, modifier.levels)
    body = bpy.data.objects["Primary coachwork"]
    nose = nose_form.ShoulderPress(lighting.section_data()[0])
    nose.form(body)
    form_front_fenders(body, Fender(read(HERE / "front-fender-form.json")))
    floor = bpy.data.objects["Floor | continuous double Venturi undertray"]
    floor_form.make(floor)
    greenhouse.install(bpy.data.objects["Cockpit and engine-cover envelope"])
    sidepod_form.form_seats(body)
    rear_form.install(body)
    Clamshell().form(body)
    optical_edge = lighting.build(body)
    nose_form.ShoulderPress(optical_edge).form(body)
    sidepod_form.join_shoulders(body)
    engine_cover_seat.install(body)
    liners(list(bpy.context.scene.objects))
    wheels()
    installed.install(body)
    installed.wheel_carriers()
    installed.seat_wiper()
    spec = read(HERE / "tessellation.json")
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        authored = next(
            (m.levels for m in obj.modifiers if m.type == "SUBSURF"),
            spec["standardLevel"],
        )
        level = spec["componentLevels"].get(
            obj.name, min(authored, 2) if "Role" in obj else spec["standardLevel"]
        )
        if not 0 <= level <= 2:
            raise ValueError(f"Subdivision above level 2 requested on {obj.name}")
        for mod in obj.modifiers:
            if mod.type == "SUBSURF":
                mod.levels = mod.render_levels = level
                mod.use_limit_surface = True
    floor_form.seats(floor, list(bpy.context.scene.objects))
    finishes.apply()
    formed_openings.install(body, bpy.data.objects["Engine spine and fin envelope"])
    totals = assembled_triangles()
    n = sum(totals.values())
    if n > spec["maximumAssembledTriangles"]:
        raise ValueError(
            f"{n:,} assembled triangles exceed the permitted {spec['maximumAssembledTriangles']:,}"
        )
    sc = bpy.context.scene
    sc["Model"] = "Final-design Red Bull RB17 · R57"
    sc["Assembled triangles"] = n
    output.parent.mkdir(exist_ok=True, parents=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()), compress=True)
    result = {
        "target": spec["targetAssembledTriangles"],
        "ceiling": spec["maximumAssembledTriangles"],
        "assembledTriangles": n,
        "instances": len(totals),
        "trianglesByInstalledPart": totals,
    }
    if glb:
        glb.parent.mkdir(exist_ok=True, parents=True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb.resolve()),
            export_format="GLB",
            export_apply=True,
            export_yup=True,
            export_cameras=False,
            export_lights=False,
        )
        actual, stored = glb_count(glb)
        if actual != n:
            raise ValueError(
                f"Runtime triangle count {actual} differs from evaluated {n}"
            )
        result.update(GLBAssembledTriangles=actual, GLBTrianglesInDefinitions=stored)
    if counts:
        counts.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{n:,} assembled triangles", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--glb", type=Path)
    cli.add_argument("--counts", type=Path)
    args = cli.parse_args()
    build(args.output, args.glb, args.counts)
