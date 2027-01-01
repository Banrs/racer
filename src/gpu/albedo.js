// The GPU paints one array layer, makes all its mips, then stores 4 x 4
// blocks. The renderer samples these directly, including anisotropic taps.
// Keep normals linear and uncompressed. On adapters without BC the paint
// target is the final array and there is no encode pass.
import { gpu, texture, buffer, computePassPipeline, bindGroup, dispatch2D } from './device.js';

const FORMAT = 'bc3-rgba-unorm-srgb';
const ENCODE = /* wgsl */`
@group(0) @binding(0) var img: texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> data: array<vec4u>;

fn readTexel(id: vec3u, i: u32, size: vec2u) -> vec4f {
  let p = id.xy * 4u + vec2u(i & 3u, (i >> 2u));
  return textureLoad(img, min(p, size - 1u), 0);
}
fn rgb565(x: vec3u) -> u32 { return (x.r << 11u) | (x.g << 5u) | x.b; }
@compute @workgroup_size(8, 8, 1)
fn encode(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(img);
  let blocks = (size + 3u) >> vec2u(2);
  if (any(id.xy >= blocks)) { return; }
  let dest = id.y * ((blocks.x + 15u) & ~15u) + id.x;
  var lo = vec4f(1); var hi = vec4f(0);
  for (var i = 0u; i < 16u; i++) {
    let c = readTexel(id, i, size);
    lo = min(lo, c); hi = max(hi, c);
  }
  // Project on the bounding-box diagonal, then fit both endpoints to
  // the four groups by least squares before quantising to 5:6:5.
  let d = hi.rgb - lo.rgb;
  let w = d * (3.0 / max(dot(d, d), 1e-8));
  var total = vec4f(0); var delta = vec4f(0);
  for (var i = 0u; i < 16u; i++) {
    let c = readTexel(id, i, size);
    let k = round(dot(c.rgb - lo.rgb, w));
    let v = vec4f(c.rgb, k);
    total += v; delta += v * k;
  }
  let stride = (delta.rgb * 16.0 - total.rgb * total.w) / max(delta.w * 16.0 - total.w * total.w, 1.0);
  let intercept = (total.rgb - stride * total.w) / 16.0;
  let q = vec4f(31, 63, 31, 255);
  let lower = saturate(intercept) * q.rgb;
  let upper = saturate(intercept + 3.0 * stride) * q.rgb;
  // Share half the lower endpoint rounding error with the upper one.
  let v = clamp(upper + (lower - round(lower)) * 0.5, vec3f(0), q.rgb);
  let a = vec4u(round(vec4f(lower, lo.a * 255.0)));
  let b = vec4u(round(vec4f(v, hi.a * 255.0)));
  let base = vec4f(a) / q;
  let dir = vec4f(b) / q - base;
  let axis = dir.rgb * (3.0 / max(dot(dir.rgb, dir.rgb), 1e-8));
  let range = 7.0 / max(dir.a, 1e-8);
  var rgb = 0u; var low = 0u; var high = 0u;
  for (var i = 16u; i > 0u; i--) {
    let dif = readTexel(id, i - 1u, size) - base;
    let code = u32(round(clamp(dot(dif.rgb, axis), 0.0, 3.0)));
    rgb = (rgb << 2u) | vec4u(0, 2, 3, 1)[code];
    let ix = 7u - u32(round(clamp(dif.a * range, 0.0, 7.0)));
    high = (high << 3u) | (low >> 29u);
    low = (low << 3u) | select(ix + 1u, ix / 7u, ix == 0u || ix == 7u);
  }
  data[dest] = vec4u(b.a | (a.a << 8u) | (low << 16u), (low >> 16u) | (high << 16u), rgb565(a.rgb) | (rgb565(b.rgb) << 16u), rgb);
}`;

let pipeline;
function albedoEncoder() {
  if (gpu.features.has('texture-compression-bc')) return pipeline ??= computePassPipeline('compress-albedo', ENCODE, 'encode');
}
function albedoArray(label, width, height, layers, mips) {
  const bc = gpu.features.has('texture-compression-bc');
  const usage = GPUTextureUsage.TEXTURE_BINDING | (bc ? GPUTextureUsage.COPY_DST : GPUTextureUsage.RENDER_ATTACHMENT);
  return texture(label, bc ? FORMAT : 'rgba8unorm-srgb', width, height, { layers, mips, usage });
}

function paintAlbedo(out, pipe) {
  if (!pipe) return { image: out, layer: l => l, store() {}, destroy() {} };
  const { width, height, mipLevelCount } = out, d = gpu.device;
  // Encode the sRGB bytes themselves. Render and reduce in linear light.
  const image = d.createTexture({ label: 'albedo-layer', size: [width, height], mipLevelCount,
    format: 'rgba8unorm-srgb', viewFormats: ['rgba8unorm'], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  const blocks = buffer('albedo-blocks', 256 * Math.ceil(width / 64) * Math.ceil(height / 4), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const levels = Array.from({ length: mipLevelCount }, (_, m) => {
    const view = image.createView({ format: 'rgba8unorm', baseMipLevel: m, mipLevelCount: 1 });
    const x = Math.max(1, Math.ceil((width >> m) / 4)), y = Math.max(1, Math.ceil((height >> m) / 4));
    return { x, y, group: bindGroup(pipe, 0, [view, blocks]) };
  });
  return {
    image, layer: () => 0,
    store(enc, layer) {
      levels.forEach(({ x, y, group }, mipLevel) => {
        const pass = enc.beginComputePass({ label: 'albedo-encode' });
        dispatch2D(pass, pipe, group, x, y); pass.end();
        // Rows align to 256 bytes, even for the final 1 x 1 mip.
        enc.copyBufferToTexture({ buffer: blocks, bytesPerRow: 256 * Math.ceil(x / 16) },
          { texture: out, mipLevel, origin: [0, 0, layer] }, [x * 4, y * 4]);
      });
    },
    destroy() { image.destroy(); blocks.destroy(); },
  };
}

export { albedoArray, albedoEncoder, paintAlbedo };
