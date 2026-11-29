"""Sweep the RB17 flap through its exported game rig and check it against the assembled car."""
import argparse
import hashlib
import json
from pathlib import Path

import bpy  # Registers mathutils in the renderer's Python environment.
import numpy as np
from mathutils.bvhtree import BVHTree


def check(dump, out):
    meta = json.loads((dump / "mesh.json").read_text())
    raw = (dump / "mesh.bin").read_bytes()
    rig = meta.get("rearWingRig")
    if not rig:
        raise ValueError("Re-export the mesh with tools/rb17/dump.mjs to include its rear wing pivot.")
    hinge = rig[0]
    if any(a["pivot"] != hinge["pivot"] or a["part"] != hinge["part"] or a["axis"] != [1, 0, 0] for a in rig):
        raise ValueError("Expected both rear flap controls on the same transverse hinge.")
    meshes = {}
    for obj in meta["objects"]:
        n, t = obj["vertices"], obj["triangles"]
        xyz = np.frombuffer(raw, "<f4", n * 3, obj["positions"]).reshape(-1, 3)
        faces = np.frombuffer(raw, "<u4", t * 3, obj["indices"]).reshape(-1, 3)
        parts = np.frombuffer(raw, "u1", n, obj["parts"])
        meshes[obj["name"]] = (xyz, faces, parts[faces[:, 0]])

    xyz, faces, parts = meshes["rear"]
    vertices, triangles = np.unique(faces[parts == hinge["part"]], return_inverse=True)
    triangles = triangles.reshape(-1, 3).tolist()
    pivot = np.array(hinge["pivot"])[[2, 0, 1]]  # MODEL [w,h,s] -> dump [s,w,h]
    s, w, h = (xyz[vertices] - pivot).T
    lo = sum(min(a["angle"]) for a in rig)
    hi = sum(max(a["angle"]) for a in rig)
    angles = np.unique(np.r_[np.linspace(lo, hi, 81), 0.0])
    poses = [pivot + np.column_stack((s*np.cos(a) + h*np.sin(a), w, h*np.cos(a) - s*np.sin(a))) for a in angles]
    low = np.min([p.min(axis=0) for p in poses], axis=0)
    high = np.max([p.max(axis=0) for p in poses], axis=0)
    fixed = {}
    for name, (xyz, faces, parts) in meshes.items():
        if name == "rear":
            faces = faces[parts != hinge["part"]]
        points = xyz[faces]
        near = np.all((points.max(axis=1) >= low) & (points.min(axis=1) <= high), axis=1)
        if near.any():
            idx, local = np.unique(faces[near], return_inverse=True)
            fixed[name] = BVHTree.FromPolygons(xyz[idx].tolist(), local.reshape(-1, 3).tolist(), all_triangles=True)

    collisions = []
    for angle, points in zip(angles, poses):
        flap = BVHTree.FromPolygons(points.tolist(), triangles, all_triangles=True)
        for name, geometry in fixed.items():
            overlaps = flap.overlap(geometry)
            if overlaps:
                collisions.append({"angleRad": float(angle), "mesh": name, "trianglePairs": len(overlaps)})
    report = {"meshSha256": hashlib.sha256(raw).hexdigest(), "rig": rig, "objects": list(meshes),
              "sampleCount": len(angles), "rangeRad": [lo, hi], "includesNeutral": True, "collisions": collisions}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(angles)} flap positions, {len(collisions)} contacts with other meshes or fixed rear geometry")
    return bool(collisions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dump", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    raise SystemExit(check(args.dump, args.out))
