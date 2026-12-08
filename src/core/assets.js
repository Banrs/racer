// Binary assets: the files of src/assets/, by name. Node (tests, tools, the race server run from the repository) reads
// them here; the built page replaces this module with one that reads the text blocks tools/build.mjs embeds instead.
import { readFile } from 'node:fs/promises';

async function assetBytes(name) {
  const file = await readFile(new URL(`../assets/${name}`, import.meta.url));
  return new Uint8Array(file.buffer, file.byteOffset, file.byteLength);
}

export { assetBytes };
