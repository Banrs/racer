"""Export the final RB17 GLB as a self-contained Alpenglow CarModel.

Run with Python 3 and NumPy. Source geometry, normals and triangle ordering come
from the published GLB. The generated JavaScript needs only browser APIs.
"""
import argparse
import base64
import gzip
import hashlib
import json
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from package import FRONT_AXLE, REAR_AXLE, FRONT_RADIUS, REAR_RADIUS, RIM_BEAD_DIAMETER

ROOT = Path(__file__).resolve().parent.parent
MID_AXLE = (FRONT_AXLE + REAR_AXLE) / 2
# Blender +X points aft. Blender's standard glTF exporter maps (X,Y,Z) to
# (X,Z,-Y). Alpenglow uses (+right,+up,+aft) with the axle midpoint at z=0.
GLTF_TO_GAME = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
COMPONENTS = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
ARITY = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
ZONES = {'PAINT': 0, 'ACCENT': 1, 'CARBON': 2, 'GLASS': 3, 'HEADLIGHT': 4,
         'TAILLIGHT': 5, 'TYRE': 6, 'RIM': 7, 'METAL': 8}
CORNERS = ('FL', 'FR', 'RL', 'RR')


class Glb:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        magic, version, total = struct.unpack_from('<4sII', raw)
        if magic != b'glTF' or version != 2 or total != len(raw):
            raise ValueError('Expected a complete binary glTF 2.0 file')
        self.sha = hashlib.sha256(raw).hexdigest()
        offset = 12
        chunks = {}
        while offset < total:
            size, kind = struct.unpack_from('<I4s', raw, offset)
            offset += 8
            chunks[kind] = memoryview(raw)[offset:offset + size]
            offset += size
        self.doc = json.loads(bytes(chunks[b'JSON']))
        self.binary = chunks[b'BIN\0']
        self.accessors = {}
        if len(self.doc.get('buffers', [])) != 1 or self.doc['buffers'][0].get('uri'):
            raise ValueError('Package the source as one self-contained GLB')

    def _view(self, view_index, byte_offset, dtype, columns, count):
        view = self.doc['bufferViews'][view_index]
        stride = view.get('byteStride', columns * dtype.itemsize)
        origin = view.get('byteOffset', 0) + byte_offset
        if view.get('buffer', 0) != 0 or 'EXT_meshopt_compression' in view.get('extensions', {}):
            raise ValueError('Export the uncompressed buffer from the editable source')
        last = byte_offset + (count - 1) * stride + dtype.itemsize * columns if count else byte_offset
        if last > view['byteLength']:
            raise ValueError('Accessor extends past its buffer view')
        return np.ndarray((count, columns), dtype, buffer=self.binary,
                          offset=origin, strides=(stride, dtype.itemsize))

    def accessor(self, index):
        if index in self.accessors:
            return self.accessors[index]
        acc = self.doc['accessors'][index]
        columns, count = ARITY[acc['type']], acc['count']
        dtype = np.dtype(COMPONENTS[acc['componentType']])
        if 'bufferView' in acc:
            data = self._view(acc['bufferView'], acc.get('byteOffset', 0), dtype, columns, count)
        else:
            data = np.zeros((count, columns), dtype)
        if 'sparse' in acc:
            sparse = acc['sparse']
            indices, values = sparse['indices'], sparse['values']
            idx = self._view(indices['bufferView'], indices.get('byteOffset', 0),
                             np.dtype(COMPONENTS[indices['componentType']]), 1, sparse['count']).ravel()
            data = data.copy()
            data[idx] = self._view(values['bufferView'], values.get('byteOffset', 0), dtype,
                                   columns, sparse['count'])
        if acc.get('normalized') and np.issubdtype(dtype, np.integer):
            data = np.maximum(data.astype(np.float64) / np.iinfo(dtype).max, -1.)
        self.accessors[index] = data
        return data


def local_matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=float).reshape(4, 4).T
    x, y, z, w = node.get('rotation', (0., 0., 0., 1.))
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.array(node.get('scale', (1., 1., 1.)))
    matrix[:3, 3] = node.get('translation', (0., 0., 0.))
    return matrix


def material_zone(material):
    tag = material.get('extras', {}).get('rb17Zone')
    if isinstance(tag, str):
        return ZONES[tag.upper()]
    if tag is not None:
        if tag not in ZONES.values():
            raise ValueError(f'Unknown material zone {tag!r}')
        return tag

    name = material.get('name', '').lower()
    emission = np.array(material.get('emissiveFactor', (0, 0, 0)))
    pbr = material.get('pbrMetallicRoughness', {})
    if any(w in name for w in ('taillight', 'tail light', 'rain light', 'stop lamp', 'rear led', 'rear light', 'ruby lens')):
        return ZONES['TAILLIGHT']
    if emission.max() > .001:
        return ZONES['TAILLIGHT' if emission[0] > 2.2 * max(emission[1], emission[2]) else 'HEADLIGHT']
    if any(w in name for w in ('headlight', 'daylight', 'daytime', 'emitter', 'phosphor')):
        return ZONES['HEADLIGHT']
    if any(w in name for w in ('glass', 'glazing', 'windscreen', 'polycarbonate', 'optical lens')):
        return ZONES['GLASS']
    if 'accent' in name:
        return ZONES['ACCENT']
    if any(w in name for w in ('paint', 'pearl', 'ceramic silver', 'silver body')):
        return ZONES['PAINT']
    if any(w in name for w in ('tyre', 'tire', 'slick rubber')):
        return ZONES['TYRE']
    if 'barrel' in name:
        return ZONES['RIM']
    if any(w in name for w in ('disc', 'rotor', 'brake', 'caliper', 'titanium', 'alloy', 'steel',
                                'aluminium', 'aluminum', 'exhaust', 'mirror', 'anodised', 'anodized')):
        return ZONES['METAL']
    if any(w in name for w in ('carbon', 'composite', 'twill', 'rubber', 'cloth', 'foam', 'alcantara', 'laminate',
                                'weave', 'gasket', 'silicone', 'suede', 'leather', 'fabric')):
        return ZONES['CARBON']
    if pbr.get('metallicFactor', 1.) >= .6:
        return ZONES['METAL']
    return ZONES['PAINT' if max(pbr.get('baseColorFactor', (1., 1., 1.))[:3]) > .35 else 'CARBON']


@dataclass
class Piece:
    name: str
    material: str
    corner: str | None
    zone: int
    aero: str | None
    pivot: tuple | None
    positions: np.ndarray
    normals: np.ndarray
    indices: np.ndarray
    ao: np.ndarray | None


def scene_parts(glb):
    doc = glb.doc
    pieces, markers = [], {}

    def visit(node_id, parent, inherited):
        node = doc['nodes'][node_id]
        world = parent @ local_matrix(node)
        tags = {**inherited, **node.get('extras', {})}
        offset = GLTF_TO_GAME @ world[:3, 3] - (0, 0, MID_AXLE)
        if 'rb17Anchor' in node.get('extras', {}):
            markers.setdefault(tags['rb17Anchor'], []).append(offset.tolist())
        if 'mesh' in node:
            if 'skin' in node:
                raise ValueError('Bake skeletal deformation for the glTF car-slot export')
            mesh = doc['meshes'][node['mesh']]
            tag = {**mesh.get('extras', {}), **tags}
            role = tag.get('rb17Role', 'body')
            corner = tag.get('rb17Corner') if role == 'wheel' else None
            if role == 'wheel' and corner not in CORNERS:
                raise ValueError(f'Missing wheel corner on {node.get("name")}')
            aero = tag.get('rb17Aero')
            if aero not in (None, 'frontFlap', 'rearWing'):
                raise ValueError(f'Unknown aero channel {aero!r}')
            pivot = tag.get('rb17Pivot')
            if pivot is not None:
                if len(pivot) != 3 or not np.isfinite(pivot).all():
                    raise ValueError(f'Invalid authored Blender-space hinge on {node.get("name")}')
                pivot = (float(pivot[1]), float(pivot[2]), float(pivot[0]) - MID_AXLE)
            linear = GLTF_TO_GAME @ world[:3, :3]
            inverse = np.linalg.inv(linear)
            mirrored = np.linalg.det(linear) < 0.
            for primitive in mesh['primitives']:
                if primitive.get('mode', 4) != 4 or primitive.get('targets') or 'KHR_draco_mesh_compression' in primitive.get('extensions', {}):
                    raise ValueError('Expected static, uncompressed triangle primitives')
                attrs = primitive['attributes']
                pos = glb.accessor(attrs['POSITION']) @ linear.T + offset
                normals = glb.accessor(attrs['NORMAL']) @ inverse
                norm = np.linalg.norm(normals, axis=1)
                if np.any(norm < 1e-8) or not np.isfinite(pos).all() or not np.isfinite(norm).all():
                    raise ValueError(f'Non-finite positions or invalid normals in {node.get("name")}')
                normals /= norm[:, None]
                idx = glb.accessor(primitive['indices']).ravel() if 'indices' in primitive else np.arange(len(pos))
                if len(idx) % 3 or len(idx) == 0 or idx.max() >= len(pos) or idx.min() < 0:
                    raise ValueError(f'Invalid triangle indices in {node.get("name")}')
                idx = idx.reshape(-1, 3)
                if mirrored:
                    idx = idx[:, [0, 2, 1]]
                material = doc.get('materials', [])[primitive['material']] if 'material' in primitive else {}
                ao_id = attrs.get('_AO', attrs.get('_OCCLUSION'))
                ao = glb.accessor(ao_id)[:, 0] if ao_id is not None else None
                # glTF permits material primitives to reuse a POSITION accessor.
                # Anchor measurements and GPU counts must use the vertices this
                # primitive actually references, including a shared accessor.
                used = np.unique(idx)
                if len(used) != len(pos):
                    idx = np.searchsorted(used, idx)
                    pos = pos[used]
                    normals = normals[used]
                    if ao is not None:
                        ao = ao[used]
                pieces.append(Piece(node.get('name', mesh.get('name', '')), material.get('name', 'Default'),
                                    corner, material_zone(material), aero, pivot, pos.astype('<f4'),
                                    normals.astype('<f4'), idx.astype('<u4').ravel(), ao))
        for child in node.get('children', []):
            visit(child, world, tags)

    scene = doc['scenes'][doc.get('scene', 0)]
    for root in scene['nodes']:
        visit(root, np.eye(4), {})
    return pieces, markers


def bounds(points):
    return np.array([points.min(axis=0), points.max(axis=0)])


def joined(pieces, label):
    if not pieces:
        raise ValueError(f'No geometry for {label}')
    return np.concatenate([p.positions for p in pieces])


def wheel_geometry(pieces):
    centres, widths = {}, {}
    for corner in CORNERS:
        tyres = [p for p in pieces if p.corner == corner and p.zone == ZONES['TYRE']]
        bbox = bounds(joined(tyres, f'{corner} tyre'))
        axle, radius = (FRONT_AXLE, FRONT_RADIUS) if corner.startswith('F') else (REAR_AXLE, REAR_RADIUS)
        centre = np.array([np.mean(bbox[:, 0]), radius, axle - MID_AXLE])
        if (centre[0] > 0) != corner.endswith('R'):
            raise ValueError(f'{corner} is on the wrong side of the chassis')
        measured_axle = float(np.mean(bbox[:, 2]))
        if abs(measured_axle - centre[2]) > .0006:
            raise ValueError(f'{corner} axle station differs from the package by {measured_axle-centre[2]:.6f} m')
        radial_error = np.max(np.abs(bbox[:, 2] - centre[2])) - radius
        if abs(radial_error) > .012 or abs(bbox[0, 1]) > .008:
            raise ValueError(f'{corner} tyre conflicts with the source package hardpoints')
        centres[corner] = centre
        widths[corner] = float(bbox[1, 0] - bbox[0, 0])
    return centres, widths


def rounded(v):
    return [round(float(n), 7) for n in v]


def measure_bead_seats(pieces, centres):
    """Check the two cylindrical lands that locate each tyre on its rim."""
    result = {}
    for corner in CORNERS:
        barrels = [p for p in pieces if p.corner == corner and 'barrel' in p.name.lower()
                   and p.zone == ZONES['RIM']]
        if not barrels:
            continue
        local = joined(barrels, 'rim barrel') - centres[corner]
        radii = np.hypot(local[:, 1], local[:, 2])
        target = RIM_BEAD_DIAMETER / 2
        land = np.abs(radii - target) < .00006
        spans = []
        for side in (-1, 1):
            strip = local[land & (local[:, 0] * side > 0)]
            if len(strip) < 32:
                raise ValueError(f'{corner} lacks its nominal circular bead seat')
            angles = np.arctan2(strip[:, 1], strip[:, 2]) + np.pi
            occupied = np.unique(np.floor(angles * (32 / (2 * np.pi))).astype(int) % 32)
            span = np.ptp(strip[:, 0])
            if len(occupied) < 30 or span < .007:
                raise ValueError(f'{corner} bead land is incomplete')
            spans.append(round(float(span), 6))
        result[corner] = {'diameter': round(float(np.median(radii[land]) * 2), 6),
                          'landWidths': spans}
    return result


def model_anchors(pieces, markers, car_bounds):
    out = {}
    for key, material in [('headlights', 'HEADLIGHT'), ('taillights', 'TAILLIGHT')]:
        if key in markers:
            pair = sorted(markers[key], key=lambda p: p[0])
            if len(pair) != 2:
                raise ValueError(f'Expected one {key} marker per side')
            out[key] = [rounded(v) for v in pair]
            continue
        lamps = joined([p for p in pieces if p.zone == ZONES[material] and p.corner is None], key)
        pair = []
        for side in [-1., 1.]:
            side_points = lamps[lamps[:, 0] * side > 0.25 * max(abs(car_bounds[:, 0]))]
            if len(side_points) == 0:
                raise ValueError(f'Missing {key} on one side')
            # Place the socket on the outboard light units. Each end also has a
            # long inboard DRL whose centre alone would put the beam too far in.
            lateral = side_points[:, 0] * side
            selected = side_points[lateral >= np.quantile(lateral, .55)] if key == 'headlights' else side_points
            pair.append(rounded(bounds(selected).mean(axis=0)))
        out[key] = pair
    if 'exhausts' in markers:
        out['exhausts'] = [rounded(v) for v in markers['exhausts']]
    else:
        exhaust = [p for p in pieces if any(w in p.name.lower() for w in ('exhaust', 'tailpipe'))]
        rims = [p for p in exhaust if any(w in p.name.lower() for w in ('lip', 'outlet', 'tip', 'rim'))]
        polished = [p for p in rims if any(w in p.material.lower() for w in ('brushed', 'polished', 'brightwork'))]
        points = joined(polished or rims or exhaust, 'exhaust outlet')
        out['exhausts'] = [rounded(bounds(points).mean(axis=0))]
    body = joined([p for p in pieces if p.corner is None], 'body')
    camera_z = -.38 * (REAR_AXLE - FRONT_AXLE)
    cowl = body[(np.abs(body[:, 0]) < .18) & (np.abs(body[:, 2] - camera_z) < .14)]
    camera_y = float(cowl[:, 1].max()) + .045 if len(cowl) else .82 * car_bounds[1, 1]
    out['bonnet'] = rounded(markers.get('bonnet', [[0., camera_y, camera_z]])[0])
    out['chase'] = rounded(markers.get('chase', [[0., .66 * car_bounds[1, 1], 0.]])[0])
    return out


def articulations(pieces):
    specs, part_ids = [], {}
    for name in ('frontFlap', 'rearWing'):
        movable = [p for p in pieces if p.aero == name and p.corner is None]
        if not movable:
            continue
        pivots = {p.pivot for p in movable if p.pivot is not None}
        if len(pivots) > 1:
            raise ValueError(f'Conflicting hinges declared for {name}')
        if pivots:
            pivot = rounded(next(iter(pivots)))
        else:
            # A transverse hinge 28% aft of the leading edge gives an untagged
            # movable surface a stable pivot when its section is revised.
            points = joined(movable, name)
            centre = points[np.abs(points[:, 0]) <= .6 * np.max(np.abs(points[:, 0]))]
            bridge = centre if len(centre) else points
            lo, hi = bounds(bridge)
            z = lo[2] + .28 * (hi[2] - lo[2])
            distance = np.abs(bridge[:, 2] - z)
            y = np.median(bridge[distance <= max(.004, np.quantile(distance, .1)), 1])
            pivot = rounded([0., y, z])
        part = len(part_ids) + 1
        part_ids[name] = part
        hinge = dict(part=part, pivot=pivot, axis=[1, 0, 0])
        specs.append(dict(hinge, channel=name, angle=[.07 if name == 'frontFlap' else .13, 0]))
        if name == 'rearWing':
            specs.append(dict(hinge, channel='airBrake', angle=[0, -.32]))
    return part_ids, specs


def share_vertices(mesh):
    """Remove glTF UV/material seam copies with identical game attributes."""
    fields = [('positions', '<f4', 3), ('normals', '<f4', 3), ('zones', 'u1')]
    if 'parts' in mesh:
        fields.append(('parts', 'u1'))
    if 'ao' in mesh:
        fields.append(('ao', '<f4'))
    keys = [column[0] for column in fields]
    records = np.empty(len(mesh['zones']), dtype=np.dtype(fields))
    for key in keys:
        records[key] = mesh[key]
    _, first, inverse = np.unique(records, return_index=True, return_inverse=True)
    # Retain the original first occurrence order, as well as the complete
    # source triangle ordering and winding.
    order = np.argsort(first)
    retained = first[order]
    remap = np.empty(len(order), dtype='<u4')
    remap[order] = np.arange(len(order), dtype='<u4')
    mesh['indices'] = remap[inverse.reshape(-1)[mesh['indices']]]
    for key in keys:
        mesh[key] = mesh[key][retained]
    return mesh


def pack_mesh(pieces, offset, part_ids):
    vertices = 0
    indices = []
    for p in pieces:
        indices.append(p.indices + vertices)
        vertices += len(p.positions)
    mesh = dict(positions=(joined(pieces, 'mesh') - offset).astype('<f4'),
                normals=np.concatenate([p.normals for p in pieces]).astype('<f4'),
                indices=np.concatenate(indices).astype('<u4'),
                zones=np.concatenate([np.full(len(p.positions), p.zone, 'u1') for p in pieces]))
    if part_ids:
        mesh['parts'] = np.concatenate([np.full(len(p.positions), part_ids.get(p.aero, 0), 'u1')
                                        for p in pieces])
    if any(p.ao is not None for p in pieces):
        mesh['ao'] = np.concatenate([np.ones(len(p.positions)) if p.ao is None else p.ao for p in pieces]).astype('<f4')
        if not np.isfinite(mesh['ao']).all() or np.any((mesh['ao'] < 0.) | (mesh['ao'] > 1.)):
            raise ValueError('Vertex ambient occlusion is outside 0..1')
    return share_vertices(mesh)


def build(glb):
    pieces, markers = scene_parts(glb)
    centres, widths = wheel_geometry(pieces)
    bbox = bounds(joined(pieces, 'vehicle'))
    lengths = bbox[1] - bbox[0]
    dims = dict(wheelbase=round(REAR_AXLE-FRONT_AXLE, 7),
                trackF=round(float(centres['FR'][0]-centres['FL'][0]), 7),
                trackR=round(float(centres['RR'][0]-centres['RL'][0]), 7),
                wheelRadius=FRONT_RADIUS, length=round(float(lengths[2]), 7),
                width=round(float(lengths[0]), 7), height=round(float(bbox[1, 1]), 7))
    physics = dict(dims, halfExtents=rounded([max(abs(bbox[:, 0])), dims['height']/2, max(abs(bbox[:, 2]))]))
    part_ids, arts = articulations(pieces)
    body = pack_mesh([p for p in pieces if p.corner is None], np.zeros(3), part_ids)
    wheel = pack_mesh([p for p in pieces if p.corner == 'FR'], centres['FR'], {})
    count = lambda m: {'vertices': len(m['zones']), 'triangles': len(m['indices'])//3}
    counts = {'body': count(body), 'canonicalWheel': count(wheel)}
    counts['assembled'] = {key: counts['body'][key] + 4 * counts['canonicalWheel'][key]
                           for key in counts['body']}
    if counts['assembled']['triangles'] > 500_000 or counts['assembled']['vertices'] > 250_000:
        raise ValueError(f'Assembled game car exceeds the mesh budget: {counts["assembled"]}')
    material_zones = {p.material: p.zone for p in pieces}
    src = {'sha256': glb.sha, 'bounds': [rounded(c) for c in bbox],
           'wheelCenters': {key: rounded(v) for key, v in centres.items()},
           'wheelWidths': {key: round(v, 7) for key, v in widths.items()},
           'frontRadius': FRONT_RADIUS, 'rearRadius': REAR_RADIUS, 'nominalRimBeadDiameter': RIM_BEAD_DIAMETER,
           'measuredRimBeadSeats': measure_bead_seats(pieces, centres),
           'vertices': sum(len(p.positions) for p in pieces),
           'triangles': sum(len(p.indices)//3 for p in pieces)}
    meta = {'format': 'Alpenglow CarModel', 'target': {'module': 'world/carslot.js',
            'inspectedRevision': '1795413046-5420'}, 'dims': dims, 'physics': physics, 'source': src,
            'anchors': model_anchors(pieces, markers, bbox), 'articulations': arts,
            'counts': counts, 'materialZones': dict(sorted(material_zones.items()))}
    data = bytearray()
    views = {}
    for name, part in [('body', body), ('wheel', wheel)]:
        views[name] = {}
        for key, arr in part.items():
            data.extend(b'\x00' * (-len(data) % 4))
            views[name][key] = [len(data), arr.size]
            data.extend(arr.tobytes())
    return meta, views, data


def export(source, destination):
    meta, views, raw = build(Glb(source))
    encoded = base64.b64encode(gzip.compress(raw, compresslevel=8, mtime=0)).decode('ascii')
    js = JS.replace('/* METADATA */', json.dumps(meta, indent=2))
    js = js.replace('/* BUFFER_VIEWS */', json.dumps(views, indent=2))
    js = js.replace('/* PAYLOAD */', '\n'.join(encoded[i:i+240] for i in range(0, len(encoded), 240)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.alpenglow-') as staging:
        temporary = Path(staging) / destination.name
        temporary.write_text(js, encoding='utf-8')
        temporary.replace(destination)
    return meta


JS = """/* RB17 | Alpenglow native model
 *
 * In a single-file artifact, embed this file in its own classic script element
 * before Alpenglow's main bundle. In the game's async startup immediately
 * before the existing getCarModel() call, install the mesh with
 *
 *   await globalThis.RB17Alpenglow.install(__m["world/carslot.js"]);
 *
 * In Game.start(), pass the following property to new Race({ ... }):
 *
 *   car: globalThis.RB17Alpenglow.physics,
 *
 * These are integration instructions for a future game revision. This file
 * contains only the independent vehicle asset, data decoder and package.
 *
 * Metres. +X right, +Y up, -Z forward. Ground origin at wheelbase midpoint.
 * The decoder inflates lossless Float32 positions and normals, Uint32 indices,
 * and the game-defined Uint8 material IDs. No asset requests are made.
 *
 * The host instances the same front-right wheel on both axles and rotates it
 * for the left side. See metadata.source for the display car's individual
 * radii and widths. The host uses its zone shaders for team paint, opaque
 * glass, carbon and lamps. Painted detail, texture maps and transmission
 * remain available in the full GLB. Carbon spokes use tessellated geometry.
 * Any supplied aero angles are visual game calibration values in radians.
 */
(() => {
  "use strict";
  const metadata = /* METADATA */;
  const views = /* BUFFER_VIEWS */;
  const payload = `
/* PAYLOAD */
`;
  const types = { positions: Float32Array, normals: Float32Array, indices: Uint32Array,
                  zones: Uint8Array, parts: Uint8Array, ao: Float32Array };

  function unpack(buffer, map) {
    const mesh = {};
    for (const [name, [offset, count]] of Object.entries(map)) {
      mesh[name] = new types[name](buffer, offset, count);
    }
    return mesh;
  }

  async function decode() {
    let bytes;
    if (typeof Uint8Array.fromBase64 === "function") {
      bytes = Uint8Array.fromBase64(payload);
    } else {
      const binary = atob(payload);
      bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    }
    const decompressed = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const buffer = await new Response(decompressed).arrayBuffer();
    return {
      body: unpack(buffer, views.body),
      wheel: unpack(buffer, views.wheel),
      dims: metadata.dims,
      anchors: metadata.anchors,
      articulations: metadata.articulations
    };
  }

  let pending;
  function load() {
    pending ??= decode().catch(error => { pending = undefined; throw error; });
    return pending;
  }
  async function install(carSlot) {
    if (!carSlot || typeof carSlot.setCarModel !== "function") {
      throw new TypeError("Pass the Alpenglow world/carslot.js module to install().");
    }
    const model = await load();
    carSlot.setCarModel(model);
    return model;
  }
  globalThis.RB17Alpenglow = { load, install, metadata, physics: metadata.physics };
})();
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='?', default=ROOT/'dist/assets/rb17.glb')
    parser.add_argument('output', type=Path, nargs='?', default=ROOT/'dist/assets/rb17-alpenglow.js')
    args = parser.parse_args()
    result = export(args.source, args.output)
    print(json.dumps({'output': str(args.output), 'bytes': args.output.stat().st_size,
                      'counts': result['counts'], 'dims': result['dims']}, indent=2))
