import { build } from 'esbuild';
import { readFile, writeFile } from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const [cameraFile,output] = process.argv.slice(2);
await build({
  entryPoints:[fileURLToPath(new URL('./orbit.js',import.meta.url))],
  bundle:true, format:'esm', minify:true, legalComments:'eof', target:'es2020', outfile:output,
  plugins:[{name:'inspection-cameras', setup(b) {
    b.onResolve({filter:/^\.\.\/model\/cameras\.json$/},()=>({path:cameraFile,namespace:'survey'}));
    b.onLoad({filter:/.*/,namespace:'survey'},async()=>({contents:await readFile(cameraFile,'utf8'),loader:'json'}));
  }}]
});
const built = await readFile(output,'utf8');
await writeFile(output,built.split('\n').map(line=>line.trimEnd()).join('\n'));
