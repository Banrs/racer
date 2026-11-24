"""Measure bonnet continuity and nose-box clearance in the distributed four-wheel GLB."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cockpit_package import JOIN_SECTIONS, canopy_join
from exterior_details import service_centreline
from forebody_stations import tooling_offset
from coachwork_master import skin_at


def surface(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    vertices = [obj.matrix_world @ vertex.co for vertex in mesh.vertices]
    faces = [tuple(face.vertices) for face in mesh.loop_triangles]
    points = np.asarray(vertices, dtype=float)
    centres = points[np.asarray(faces)].mean(axis=1)
    materials = [obj.material_slots[face.material_index].name for face in mesh.loop_triangles]
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True), centres, materials


def inspect(source):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    shell, _, materials = surface(next(obj for obj in meshes if obj.name.startswith('Coachwork • faired')))
    tub, tub_centres, _ = surface(next(obj for obj in meshes if obj.name.startswith('Structure | nose box')))
    frame, _, _ = surface(next(obj for obj in meshes if obj.name.startswith('Cockpit • carbon frame')))
    path = np.array([(x + tooling_offset(float(x), float(y), skin_at(x, y).z), y)
                     for x, y in service_centreline()])
    seam_x = path[:, 0]
    segment = np.diff(path, axis=0)
    length_squared = (segment * segment).sum(axis=1)
    intersections = {}
    for name, external in [('silver clamshell', shell), ('carbon cockpit coaming', frame)]:
        intersections[name] = sum(1 for ii, _ in tub.overlap(external)
                                  if seam_x[0] < tub_centres[ii, 0] < seam_x[-1])

    misses, exposed, clearances = [], [], []
    count = 0
    down = Vector((0., 0., -1.))
    # Cover the interior of the real panel tool. Its 1.66 mm parting joint and
    # the bonded cockpit coedge have their own materials and intentional returns.
    for x in np.arange(seam_x[0] + .0075, seam_x[-1] - .0075, .005):
        shoulder = np.interp(x, seam_x, path[:, 1])
        front = x < JOIN_SECTIONS[0][0]
        inboard = 0. if front else canopy_join(x)[0] + .004
        ys = np.arange(inboard + .00025, shoulder - .004, .005)
        for y in np.concatenate((ys, -ys)):
            # Close to the rounded leading edge, lateral distance exaggerates
            # clearance from the gasket. Measure the true in-plane distance.
            delta = np.array((x, abs(y))) - path[:-1]
            t = np.clip((delta * segment).sum(axis=1) / length_squared, 0., 1.)
            if np.min(np.linalg.norm(delta - segment * t[:, None], axis=1)) < .004:
                continue
            origin = Vector((x, y, 1.35))
            p, _, face, _ = shell.ray_cast(origin, down, 1.35)
            count += 1
            if p is None or not materials[face].startswith('Body • two-stage'):
                misses.append((x, y))
                continue
            under, _, _, _ = tub.ray_cast(origin, down, 1.35)
            if under is not None:
                distance = p.z - under.z
                clearances.append(distance)
                if distance <= 0.:
                    exposed.append((x, y))
    return {'sourceGLBSHA256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'method': 'Full triangle intersection against the structural nose box and downward coverage of the removable bonnet at 5 mm intervals in vehicle coordinates.',
            'longitudinalIntervalMetres': [float(seam_x[0]), float(seam_x[-1])],
            'intersectionsWithNoseBox': intersections, 'areaSamples': count,
            'absentPaintedSkin': len(misses),
            'firstMissesMetres': [[round(float(n), 5) for n in xy] for xy in misses[:32]],
            'structureAboveSkin': len(exposed),
            'clearanceSamples': len(clearances),
            'minimumVerticalSeparationMM': round(1000 * min(clearances), 3) if clearances else None,
            'medianVerticalSeparationMM': round(1000 * float(np.median(clearances)), 3) if clearances else None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    report = inspect(args.source.resolve())
    args.output.resolve().write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if (report['absentPaintedSkin'] or report['structureAboveSkin'] or
            any(report['intersectionsWithNoseBox'].values()) or not report['clearanceSamples']):
        raise ValueError('Bonnet coverage or structural clearance failed')
