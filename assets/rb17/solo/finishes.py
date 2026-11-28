"""Install the packed PBR finishes and their physically scaled surface coordinates."""

from pathlib import Path
import bpy
import numpy as np

HERE = Path(__file__).resolve().parent


def uv_chart(mesh, style, segments=None):
    name = "Paint grain 96 mm" if style == "paint" else "Surface"
    if mesh.uv_layers.get(name) or (style != "paint" and mesh.uv_layers.active):
        return
    layer = mesh.uv_layers.new(name=name)
    v = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", v.ravel())
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    p = v[indices]
    if style == "paint":
        uv = np.c_[p[:, 0] + 0.16 * p[:, 2], p[:, 1] + 0.66 * p[:, 2]] / 0.096
    elif style == "tyre":
        # The whole rolling direction is one repeat of the directional slick map.
        phi = np.mod(np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi), 1.0)
        meridian = v[::segments, :2]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(meridian, axis=0), axis=1))]
        uv = np.c_[phi, arc[indices // segments] / arc[-1]]
        for poly in mesh.polygons:
            sl = slice(poly.loop_start, poly.loop_start + poly.loop_total)
            face = uv[sl, 0]
            if np.ptp(face) > 0.5:
                face[face < 0.5] += 1
    elif style == "wheel":
        uv = p[:, [0, 2]] / 0.012
    else:
        # Developed coordinate around the long axis of the mould. The seam lies
        # on the inboard face of the laminate. The twill repeats every 32 mm.
        centre = (v.max(0) + v.min(0)) * 0.5
        axis = int(np.argmax(np.ptp(v, axis=0)))
        other = [k for k in range(3) if k != axis]
        a, b = other
        q = p - centre
        radius = 0.25 * (np.ptp(v[:, a]) + np.ptp(v[:, b]))
        phi = np.mod(np.arctan2(q[:, b], q[:, a]) / (2 * np.pi), 1.0)
        uv = np.c_[q[:, axis], phi * 2 * np.pi * radius] / 0.032
        for poly in mesh.polygons:
            sl = slice(poly.loop_start, poly.loop_start + poly.loop_total)
            local = phi[sl]
            if np.ptp(local) > 0.5:
                uv[sl, 1][local < 0.5] += 2 * np.pi * radius / 0.032
    layer.uv.foreach_set("vector", np.asarray(uv, np.float32).ravel())


def apply():
    library = HERE / "package/finishes.blend"
    with bpy.data.libraries.load(str(library), link=False) as (src, dst):
        dst.materials = [n for n in src.materials if bpy.data.materials.get(n) is None]
    paint = "Body • two-stage ice silver metallic"
    aero = "RB17 | Exposed carbon | aero"
    duct = "RB17 | Matte twill carbon | duct"
    liner = "Carbon • wheelhouse and aperture interior"
    mapping = {
        "Silver bodywork": paint,
        "Exposed carbon masses": aero,
        "Glazed carbon coachwork": "RB17 cabin / graphite twill",
        "Laminated smoke glass": "RB17 cabin / optically tinted laminate",
        "Black ceramic glass border": "RB17 cabin / black ceramic border",
    }
    used = set()
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.data.as_pointer() in used:
            continue
        used.add(obj.data.as_pointer())
        mesh = obj.data
        style = "carbon"
        for i, mat in enumerate(mesh.materials):
            if not mat:
                continue
            target = mapping.get(mat.name)
            if (
                "wheelhouse liner" in obj.name
                or "formed carbon front wheel tub" in obj.name
            ):
                target = liner
            elif (
                "swept inlet turning wall" in obj.name or "inlet lower shoe" in obj.name
            ):
                target = duct
            elif obj.name.startswith("Michelin competition"):
                target = "Wheel · Vulcanised slick rubber"
                style = "tyre"
            elif obj.name.startswith("Wheel barrel"):
                target = "Wheel · Satin graphite barrel"
                style = "wheel"
            elif obj.name.startswith("Ten-spoke"):
                target = "Wheel · Graphite carbon weave"
                style = "wheel"
            elif obj.name.startswith("Centre lock shoulder"):
                target = "Wheel · Anodised charcoal"
                style = "wheel"
            elif "rear wheel deflector" in obj.name:
                target = aero
            elif "wishbone" in obj.name:
                target = "Suspension · satin carbon twill"
            elif "Engine spine and fin" in obj.name:
                target = "RB17 cabin / graphite twill"
            if target:
                mesh.materials[i] = bpy.data.materials[target]
        if any(m and m.name == paint for m in mesh.materials):
            uv_chart(mesh, "paint")
        if any(
            m and any(n.type == "TEX_IMAGE" for n in m.node_tree.nodes)
            for m in mesh.materials
            if m and m.node_tree
        ):
            uv_chart(mesh, style, obj.get("rb17RevolutionSegments"))
    # Images are embedded in the asset. A fresh checkout has no dependency on
    # any of the temporary names originally used to manufacture the image tiles.
    for img in bpy.data.images:
        if img.packed_file:
            raw = bytes(img.packed_file.data)
            img.filepath_raw = "//" + bpy.path.clean_name(img.name) + ".png"
            img.pack(data=raw, data_len=len(raw))
