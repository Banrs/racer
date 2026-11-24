/** Omit unused texture coordinates and tangent frames from the runtime mesh. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { listTextureInfoByMaterial, weldPrimitive } from '@gltf-transform/functions';

// Hash the expanded triangle corners. Reindexing may change vertex order, but
// every retained attribute at every triangle corner must be bitwise identical.
function cornerSignature(primitive, semantics) {
  const digest = createHash('sha256');
  const indices = primitive.getIndices().getArray();
  for (const semantic of semantics) {
    const attribute = primitive.getAttribute(semantic);
    const array = attribute.getArray();
    const size = attribute.getElementSize();
    const expanded = new array.constructor(indices.length * size);
    for (const [i, index] of indices.entries()) {
      expanded.set(array.subarray(index * size, (index + 1) * size), i * size);
    }
    digest.update(semantic);
    digest.update(new Uint8Array(expanded.buffer));
  }
  return digest.digest('hex');
}

const [source, output] = process.argv.slice(2);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
const document = await io.readBinary(await readFile(source));
const root = document.getRoot();
let removed = 0;
for (const mesh of root.listMeshes()) {
  for (const primitive of mesh.listPrimitives()) {
    const material = primitive.getMaterial();
    if (!material || !primitive.getIndices() || primitive.listTargets().length ||
        primitive.listExtensions().length || material.getExtension('KHR_materials_anisotropy')) continue;
    const untextured = listTextureInfoByMaterial(material).length === 0;
    const tangentSpace = material.getNormalTexture() ||
      material.getExtension('KHR_materials_clearcoat')?.getClearcoatNormalTexture();
    const unused = primitive.listSemantics().filter(semantic =>
      (semantic === 'TANGENT' && !tangentSpace) || (untextured && semantic.startsWith('TEXCOORD_')));
    if (unused.length === 0) continue;
    const keep = primitive.listSemantics().filter(semantic => !unused.includes(semantic));
    const before = cornerSignature(primitive, keep);
    const count = primitive.getAttribute('POSITION').getCount();
    for (const semantic of unused) primitive.setAttribute(semantic, null);
    weldPrimitive(primitive);
    assert.equal(cornerSignature(primitive, keep), before, mesh.getName());
    removed += count - primitive.getAttribute('POSITION').getCount();
  }
}
for (const accessor of root.listAccessors()) {
  if (accessor.listParents().every(parent => parent === root)) accessor.dispose();
}
await writeFile(output, await io.writeBinary(document));
console.log(`Reindexed unused texture seams. Removed ${removed} redundant vertex records in the shared meshes.`);
