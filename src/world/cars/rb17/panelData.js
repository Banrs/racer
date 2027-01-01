import { readFileSync } from 'node:fs';
import { brotliDecompressSync } from 'node:zlib';

// The RB17's painted panels. Edit one with tools/rb17/panels.mjs.
// u, v are inner knots of a bicubic surface. Each net has (u.length + 4) rows and
// (v.length + 4) columns of [aft, right, up] triples in units of step millimetres.
// Faces are loops of named edges [name, u, v, ...]. The first loop bounds the panel,
// the rest cut holes. Edges shared by name meet, edges in edges.js have a rolled lip.
const file = new URL('./panelNets.json.br', import.meta.url);
const PANEL_DATA = JSON.parse(brotliDecompressSync(readFileSync(file)));

// Integrate the differences along v, then u. Keep whole steps until
// the last multiplication to reproduce the fitted coordinates exactly.
for (const [name, panel] of Object.entries(PANEL_DATA)) {
  const channels = panel.axes, rows = panel.u.length + 4, cols = panel.v.length + 4;
  delete panel.axes;
  if (channels?.length !== 3 || channels.some(c => c.length !== rows * cols)) throw Error('Bad control net for ' + name);
  for (const c of channels) {
    for (let k = 1; k < c.length; k++) if (k % cols) c[k] += c[k - 1];
    for (let k = cols; k < c.length; k++) c[k] += c[k - cols];
  }
  panel.net = Array.from({ length: rows }, (_, i) => {
    const row = new Array(3 * cols);
    for (let j = 0; j < cols; j++) for (let k = 0; k < 3; k++) row[3*j+k] = channels[k][i*cols+j] * panel.step;
    return row;
  });
}

export { PANEL_DATA };
