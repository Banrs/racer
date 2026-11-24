/* Check the public CarModel ABI and the assembled vehicle's mesh budget.
   Run with node model/check_alpenglow.mjs [path/to/rb17-alpenglow.js]. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const asset = process.argv[2]
  ? pathToFileURL(path.resolve(process.argv[2]))
  : new URL("../dist/assets/rb17-alpenglow.js", import.meta.url);
await import(asset.href);
const pack = globalThis.RB17Alpenglow;
const model = await pack.load();
const slot = { setCarModel(value) { this.value = value; } };
assert.equal(await pack.install(slot), model);
assert.equal(slot.value, model);
assert.equal(await pack.load(), model);
const { metadata, physics } = pack;
const sibling = new URL(asset.href.replace(/-alpenglow[.]js$/, ".glb").replace(/[.]js$/, ".glb"));
const source = process.argv[3] ? pathToFileURL(path.resolve(process.argv[3])) : sibling;
if (process.argv[3] || !process.argv[2] || existsSync(source)) {
  const hash = createHash("sha256").update(readFileSync(source)).digest("hex");
  assert.equal(metadata.source.sha256, hash, "Repack the native model after changing its source GLB.");
}

function checkMesh(mesh, counts) {
  const n = counts.vertices;
  assert.ok(mesh.positions instanceof Float32Array && mesh.normals instanceof Float32Array);
  assert.ok(mesh.indices instanceof Uint32Array && mesh.zones instanceof Uint8Array);
  assert.equal(mesh.zones.length, n);
  assert.equal(mesh.positions.length, n * 3);
  assert.equal(mesh.normals.length, n * 3);
  assert.equal(mesh.indices.length, counts.triangles * 3);
  if (mesh.parts) assert.equal(mesh.parts.length, n);
  if (mesh.ao) assert.equal(mesh.ao.length, n);
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) {
    assert.ok(mesh.zones[i] <= 8);
    if (mesh.ao) assert.ok(mesh.ao[i] >= 0 && mesh.ao[i] <= 1);
    const j = i * 3;
    const length = Math.hypot(mesh.normals[j], mesh.normals[j+1], mesh.normals[j+2]);
    assert.ok(Math.abs(length - 1) < 1e-4, "A vertex normal is non-unit or non-finite.");
    for (let axis = 0; axis < 3; axis++) {
      const value = mesh.positions[j + axis];
      assert.ok(Number.isFinite(value));
      low[axis] = Math.min(low[axis], value);
      high[axis] = Math.max(high[axis], value);
    }
  }
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const a = mesh.indices[i], b = mesh.indices[i+1], c = mesh.indices[i+2];
    assert.ok(a < n && b < n && c < n);
    assert.equal(mesh.zones[a], mesh.zones[b]);
    assert.equal(mesh.zones[a], mesh.zones[c]);
  }
  return { low, high };
}

checkMesh(model.body, metadata.counts.body);
const wheel = checkMesh(model.wheel, metadata.counts.canonicalWheel);
const budget = metadata.counts.assembled;
for (const key of ["triangles", "vertices"]) {
  assert.equal(budget[key], metadata.counts.body[key] + 4 * metadata.counts.canonicalWheel[key]);
}
assert.ok(budget.triangles <= 500000);
assert.ok(budget.vertices <= 250000);
assert.ok(Math.abs(wheel.low[1] + model.dims.wheelRadius) < .01);
assert.ok(Math.abs(wheel.high[1] - model.dims.wheelRadius) < .012);
assert.ok(Math.abs(wheel.low[2] + model.dims.wheelRadius) < .012);
assert.ok(Math.abs(wheel.high[2] - model.dims.wheelRadius) < .012);
assert.equal(physics.wheelRadius, model.dims.wheelRadius);

for (const [where, point] of Object.entries(metadata.source.wheelCenters)) {
  const front = where[0] === "F", right = where[1] === "R";
  const lateral = (right ? .5 : -.5) * (front ? physics.trackF : physics.trackR);
  const axial = (front ? -.5 : .5) * physics.wheelbase;
  assert.ok(Math.abs(point[0] - lateral) < .002);
  assert.ok(Math.abs(point[2] - axial) < .002);
  assert.ok(Math.abs(point[1] - (front ? metadata.source.frontRadius : metadata.source.rearRadius)) < .001);
}
for (const seat of Object.values(metadata.source.measuredRimBeadSeats)) {
  assert.ok(Math.abs(seat.diameter - metadata.source.nominalRimBeadDiameter) < .00012);
  assert.ok(seat.landWidths.every(v => v >= .007));
}
const validPoint = value => value.length === 3 && value.every(Number.isFinite);
for (const key of ["headlights", "taillights"]) {
  const pair = model.anchors[key];
  assert.equal(pair.length, 2);
  assert.ok(pair.every(validPoint) && pair[0][0] < 0 && pair[1][0] > 0);
}
assert.ok(model.anchors.exhausts.length > 0 && model.anchors.exhausts.every(validPoint));
assert.ok(validPoint(model.anchors.bonnet) && validPoint(model.anchors.chase));
const moving = new Set(model.body.parts || []);
moving.delete(0);
for (const part of moving) {
  assert.ok(model.articulations.some(entry => entry.part === part));
}
for (const art of model.articulations) {
  assert.ok(moving.has(art.part) && validPoint(art.pivot) && validPoint(art.axis));
  assert.ok(["frontFlap","rearWing","airBrake","lowDrag"].includes(art.channel));
  assert.ok(art.angle.length === 2 && art.angle.every(Number.isFinite));
}
console.log(JSON.stringify({ verified: true, sourceSHA256: metadata.source.sha256,
  nativeMesh: budget, hardpoints: metadata.source.wheelCenters, articulations: model.articulations }, null, 2));
