"""Export the original coachwork cage for the studio's topology inspection view."""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import bpy
import numpy as np


def export(car, destination):
    panels=[o for o in bpy.context.scene.objects if o.get('rb17CoachworkCage') and o.type=='MESH']
    if not panels:raise ValueError('No editable coachwork cages')
    points=[];quads=[];control_edges=[]
    for o in panels:
        offset=len(points);points.extend(o.matrix_world @ v.co for v in o.data.vertices)
        for face in o.data.polygons:
            if len(face.vertices)!=4:raise ValueError(f'Non-quad cage face in {o.name}')
            quads.append(tuple(i+offset for i in face.vertices))
        control_edges.extend(tuple(i+offset for i in edge.vertices) for edge in o.data.edges)
    component=5123 if len(points)<=65535 else 5125
    dtype='<u2' if component==5123 else '<u4'
    positions=np.asarray([(v.x,v.z,-v.y) for v in points],dtype='<f4')
    edges=np.asarray(control_edges,dtype=dtype)
    fill=np.asarray([(a,b,c,a,c,d) for a,b,c,d in quads],dtype=dtype)

    views, binary = [], bytearray()
    for array, target in [(positions, 34962), (edges, 34963), (fill, 34963)]:
        binary.extend(b'\0' * (-len(binary) % 4))
        packed = array.tobytes()
        views.append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(packed), 'target': target})
        binary.extend(packed)
    assert len(binary) % 4 == 0
    with car.open('rb') as reader:
        source_hash = hashlib.file_digest(reader, 'sha256').hexdigest()
    materials = []
    for label, color in [('Cage surface', [.028, .050, .063]), ('Original quad edges', [.43, .68, .77])]:
        materials.append({'name': label, 'doubleSided': True, 'extensions': {'KHR_materials_unlit': {}},
                          'pbrMetallicRoughness': {'baseColorFactor': [*color, 1.0], 'metallicFactor': 0}})
    document = {
        'asset': {'version': '2.0', 'generator': 'RB17 Blender coachwork cage exporter'},
        'extensionsUsed': ['KHR_materials_unlit'], 'scene': 0, 'scenes': [{'nodes': [0]}],
        'nodes': [{'name': 'Editable clamshell, sidepod and duct cages', 'mesh': 0}],
        'meshes': [{'name': 'Unsubdivided coachwork', 'primitives': [
            {'attributes': {'POSITION': 0}, 'indices': 2, 'mode': 4, 'material': 0},
            {'attributes': {'POSITION': 0}, 'indices': 1, 'mode': 1, 'material': 1}]}],
        'materials': materials, 'bufferViews': views, 'buffers': [{'byteLength': len(binary)}],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'type': 'VEC3', 'count': len(points),
             'min': positions.min(axis=0).tolist(), 'max': positions.max(axis=0).tolist()},
            {'bufferView': 1, 'componentType': component, 'type': 'SCALAR', 'count': int(edges.size)},
            {'bufferView': 2, 'componentType': component, 'type': 'SCALAR', 'count': int(fill.size)}],
        'extras': {'sourceGLBSHA256': source_hash, 'sourceCages': [o.name for o in panels], 'sourceQuadFaces': len(quads), 'sourceEdges': len(edges)}
    }
    header = json.dumps(document, separators=(',', ':')).encode('utf-8')
    header += b' ' * (-len(header) % 4)
    content = struct.pack('<I4s', len(header), b'JSON') + header + struct.pack('<I4s', len(binary), b'BIN\0') + binary
    destination.write_bytes(struct.pack('<4sII', b'glTF', 2, len(content) + 12) + content)
    print('CAGE', len(points), len(edges), len(quads), destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_glb', type=Path)
    parser.add_argument('output_glb', type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    export(args.source_glb, args.output_glb)
