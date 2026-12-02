// Repack the frozen photo-fit module without running the fit or tessellating any surfaces.
// node tools/rb17/pack_nets.mjs input-panelData.js output-panelData.js
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [input, output] = process.argv.slice(2);
if (!output) throw new Error('Expected input and output panel module paths');
const { PANEL_DATA } = await import(pathToFileURL(input));
const source = fs.readFileSync(input, 'utf8');

// The original fit emits integer row differences (c). Later frozen files already
// store their differences from the preceding row as zigzag varints (packed).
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

const shapes = new Map();
let count = 0;
const panels = /(const (\w+) = \{\s*flip: (?:true|false),\s*net: )([\s\S]*?)(,\s*faces: \[)/g;
const compact = source.replace(panels, (_, prefix, name, definition, faces) => {
  const net = PANEL_DATA[name].net;
  const bytes = net.packed ? Buffer.from(net.packed, 'base64') : packRows(net);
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
    if (!net.packed) definition = definition.replace(/\bc: \[[\s\S]*?\]/, `packed: '${bytes.toString('base64')}'`);
  }
  count++;
  return prefix + definition + faces;
});
if (count !== Object.keys(PANEL_DATA).length) throw new Error('Unrecognized panel module layout');
fs.writeFileSync(output, compact);
