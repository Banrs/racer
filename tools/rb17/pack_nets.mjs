// Repack the frozen photo-fit module without running the fit or tessellating any surfaces.
//
//   node tools/rb17/pack_nets.mjs <input panelData.js> <output panelData.js> [--asset src/assets/rb17_panels.bin]
//
// The output module keeps the nets' knots and the trimmed outlines; their control points go to the asset (the nets one
// after another, deflated), each net naming its bytes there as packed: [start, length] (decodeNet() in panels.js).
// A net with the same knots and the same points as an earlier one, up to an integer translation, is written as that
// net plus an offset. The input's nets may be the fit's integer row differences (c: [...]), the older inline form
// (packed: '<base64>'), or the current one, read from the asset (which may be the output asset: it is read first).
import fs from 'node:fs';
import { deflateRawSync, inflateRawSync } from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const at = args.indexOf('--asset');
const asset = at >= 0 ? args.splice(at, 2)[1] : fileURLToPath(new URL('../../src/assets/rb17_panels.bin', import.meta.url));
const [input, output] = args;
if (!output || !asset) throw new Error('Expected input and output panel module paths (and optionally --asset <file>)');
const { PANEL_DATA } = await import(pathToFileURL(input));
const source = fs.readFileSync(input, 'utf8');
let current = null;                                       // the input's asset, when its nets point into one
const currentBytes = () => current ??= inflateRawSync(fs.readFileSync(asset));

// Zigzag LEB128 differences from the preceding row, the form the asset stores.
function packRows({ nu, nv, c }) {
  const stride = 3 * nv, bytes = [];
  if (c.length !== stride * nu) throw new Error('Incomplete control net');
  for (let i = 0; i < c.length; i++) {
    const delta = c[i] - (i < stride ? 0 : c[i - stride]);
    let code = ((delta << 1) ^ (delta >> 31)) >>> 0;
    while (code >= 128) { bytes.push(128 | (code & 127)); code >>>= 7; }
    bytes.push(code);
  }
  return Buffer.from(bytes);
}
function netBytes(net) {
  if (Array.isArray(net.packed)) return currentBytes().subarray(net.packed[0], net.packed[0] + net.packed[1]);
  return typeof net.packed === 'string' ? Buffer.from(net.packed, 'base64') : packRows(net);
}

const shapes = new Map(), parts = [];
let count = 0, length = 0;
const panels = /(const (\w+) = \{\s*flip: (?:true|false),\s*net: )([\s\S]*?)(,\s*faces: \[)/g;
const compact = source.replace(panels, (_, prefix, name, definition, faces) => {
  const net = PANEL_DATA[name].net;
  const bytes = netBytes(net);
  let at = 0;
  const origin = [0, 1, 2].map(axis => {
    let code = 0, shift = 0, byte;
    do {
      if (at === bytes.length || shift > 28) throw new Error('Invalid control net origin');
      byte = bytes[at++];
      code |= (byte & 127) << shift;
      shift += 7;
    } while (byte & 128);
    return ((code >>> 1) ^ -(code & 1)) + (net.offset?.[axis] ?? 0);
  });
  // With identical knots and all residuals after the origin equal, every
  // control point differs by exactly the same integer translation.
  const shape = JSON.stringify([net.nu, net.nv, net.ku, net.kv]);
  const tail = bytes.subarray(at);
  const group = shapes.get(shape) ?? [];
  const base = group.find(entry => entry.tail.equals(tail));
  if (base) {
    const offset = origin.map((v, i) => v - base.origin[i] + (base.offset?.[i] ?? 0));
    definition = origin.some((v, i) => v !== base.origin[i])
      ? `{ ...${base.name}.net, offset: ${JSON.stringify(offset)} }`
      : `${base.name}.net`;
  } else {
    group.push({ name, origin, offset: net.offset, tail });
    shapes.set(shape, group);
    const packed = `packed: [${length}, ${bytes.length}]`;
    parts.push(bytes);
    length += bytes.length;
    const points = /\bc: \[[\s\S]*?\]|\bpacked: (?:'[^']*'|\[\d+, \d+\])/;
    if (!points.test(definition)) throw new Error(`net ${name}: no control points to repack`);
    definition = definition.replace(points, packed);
  }
  count++;
  return prefix + definition + faces;
});
if (count !== Object.keys(PANEL_DATA).length) throw new Error('Unrecognized panel module layout');
fs.writeFileSync(asset, deflateRawSync(Buffer.concat(parts), { level: 9 }));
fs.writeFileSync(output, compact);
console.log(`wrote ${output} and ${asset}: ${count} panels, ${parts.length} distinct nets, ${length} bytes of control points`);
