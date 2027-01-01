// Exercise the actual WGSL with all 256 metal inputs. The last row checks
// the impostor depth codes that overlap the car and emitter bits.
import { WGSL_SHARED, WGSL_GBUFFER, MODEL } from '../src/render/common.js';
import { MAX_CAR_OCC } from '../src/render/carProfile.js';

const models = Object.keys(MODEL).length;
const rows = models + MAX_CAR_OCC * 2;
const code = WGSL_SHARED + WGSL_GBUFFER + /* wgsl */`
var<private> view: View;
@vertex fn vs(@builtin(vertex_index) k: u32) -> @builtin(position) vec4f {
  return vec4f(array<vec2f, 3>(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3))[k], 0, 1);
}
@fragment fn check(@builtin(position) at: vec4f) -> @location(0) u32 {
  let x = floor(at.x);
  let row = i32(at.y) % ${rows};
  let car = select(-1, (row - ${models}) / 2, row >= ${models});
  let model = select(row, select(${MODEL.LIT}, ${MODEL.CLEARCOAT}, (row & 1) != 0), car >= 0);
  var s = surfaceDefault();
  s.model = f32(model);
  s.N = normalize(vec3f(x * 0.01 - 1.28, at.y * 0.02 - 0.91, cos(2.0 * x)));
  s.metallic = x / 255.0;
  let lit = at.y >= ${rows}.0;
  s.emissive = select(0.0, 2500.0, lit);
  let g = packSurface(s, vec2f(0), car);
  let m = unpack4x8unorm(pack4x8unorm(g.material));
  if (at.y >= ${rows * 2}.0) {
    let tree = vec4f((128.0 + floor(x * 0.5)) / 255.0);
    return select(4u, 0u, surfaceModel(tree) == ${MODEL.FOLIAGE} && surfaceCar(tree) == -1);
  }
  if (surfaceModel(m) != model) { return 1u; }
  if (surfaceCar(m) != car) { return 2u; }
  if ((m.r > 0.25 && m.r < 0.5) != lit) { return 3u; }
  return 0u;
}`;

export const checkMaterials = page => page.evaluate(async ({ code, height }) => {
  const d = window.__ag.gpu.device, size = [256, height];
  const module = d.createShaderModule({ code });
  const pipeline = await d.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'check', targets: [{ format: 'r32uint' }] } });
  const texture = d.createTexture({ size, format: 'r32uint', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const read = d.createBuffer({ size: 1024 * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const enc = d.createCommandEncoder();
    const p = enc.beginRenderPass({ colorAttachments: [{ view: texture.createView(), clearValue: [9, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }] });
    p.setPipeline(pipeline); p.draw(3); p.end();
    enc.copyTextureToBuffer({ texture }, { buffer: read, bytesPerRow: 1024 }, size);
    d.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const checks = new Uint32Array(read.getMappedRange()), i = checks.findIndex(v => v !== 0);
    if (i !== -1) throw Error(`Material check ${checks[i]} failed on row ${i >> 8} at metal ${i & 255}/255`);
  } finally { read.destroy(); texture.destroy(); }
}, { code, height: 2 * rows + 1 });
