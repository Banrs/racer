// Signage atlas drawn with Canvas 2D: invented sponsor boards, circuit lettering, distance boards.
// 2048 x 1024, laid out in cells of 512 x 128 (hoardings are 4:1).
import { TEAMS } from '../../game/teams.js';
import { gpu, mipCount, fullscreenPipeline, WGSL_DOWN_COLOR, downsampleMips } from '../../gpu/device.js';

const W = 2048, H = 1024, CW = 512, CH = 128;
// uv rectangle [u0, v0, u1, v1] of a pixel rectangle
const signRect = (x, y, w, h) => [x / W, y / H, (x + w) / W, (y + h) / H];
const SIGNS = {
  brand: (i) => { const k = ((i % 16) + 16) % 16; return signRect((k % 4) * CW, (k >> 2) * CH, CW, CH); },
  circuit: signRect(0, 4 * CH, W, CH),          // CIRCUIT DU VAL D'ARVENNE, 16:1
  wordmark: signRect(0, 5 * CH, W, CH),         // ALPENGLOW, 16:1
  team: (i) => signRect(i % 5 * 408 + 3, 7 * CH + Math.floor(i / 5) * 64 + 3, 402, 58),
  car: (i) => signRect(420 + i * 80 + 3, 6 * CH + 24 + 3, 74, 74),
  distance: (i) => signRect(i * CH, 6 * CH, CH, CH),   // 0: 200, 1: 100, 2: 50  (square)
};

// Invented names; any resemblance to real companies is unintended.
const BRANDS = [
  ['ARVENNE', '#101a30', '#ff6a45', 800, 125], ['KRISTALP', '#e9eef2', '#0f4c81', 700, 100], ['OREVO', '#ff6a45', '#101a30', 900, 125], ['TELMARK', '#12161c', '#e9eef2', 600, 75],
  ['LUMIVA', '#f4d23c', '#161616', 800, 110], ['PICORA', '#0c6e6a', '#eaf6f2', 700, 100], ['VELANT', '#eeeeea', '#c2261e', 900, 87], ['SOLVANE', '#0e2a5c', '#bfe3f2', 600, 125],
  ['ALTIVO', '#bfe3f2', '#101a30', 800, 100], ['NIVALIS', '#f2f2f0', '#1c1c1c', 300, 125], ['QUARZA', '#3a1f5e', '#f1d9ff', 800, 100], ['HALDEN+', '#1a1a1a', '#b9e61e', 800, 87],
  ['BRISEA', '#e8f4fb', '#0a84c6', 700, 112], ['MELEZ', '#24402c', '#f1e2b0', 800, 125], ['TORRENT 3', '#c2261e', '#fff4ea', 900, 87], ["VAL D'ARVENNE", '#f2efe8', '#101a30', 600, 75],
];

function fit(ctx, text, weight, wdth, maxW, maxH) {
  let size = maxH;
  for (let k = 0; k < 12; k++) {
    ctx.font = `${weight} ${size}px Archivo, "Helvetica Neue", Arial, sans-serif`;
    try { ctx.fontStretch = wdth >= 120 ? 'extra-expanded' : wdth >= 108 ? 'expanded' : wdth <= 80 ? 'condensed' : 'normal'; } catch (e) { /* older canvas */ }
    const w = ctx.measureText(text).width;
    if (w <= maxW) break;
    size *= Math.max(0.6, maxW / w);
  }
  return size;
}

// text: the circuit's signs { banner, wordmark, brands: { index: [name, background, ink, weight, width] } } (local boards)
async function createSignAtlas(text) {
  try { await Promise.race([document.fonts.load('800 64px Archivo'), new Promise((r) => setTimeout(r, 1500))]); } catch (e) { /* fall back to system fonts */ }
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d');
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  BRANDS.map((b, i) => (text.brands && text.brands[i]) || b).forEach((b, i) => {
    const x = (i % 4) * CW, y = Math.floor(i / 4) * CH;
    ctx.fillStyle = b[1]; ctx.fillRect(x, y, CW, CH);
    ctx.fillStyle = b[2];
    // a small device beside each name so the boards do not all read as plain text
    const k = i % 4;
    ctx.save(); ctx.translate(x + 62, y + CH / 2);
    if (k === 0) { ctx.beginPath(); ctx.moveTo(-30, 24); ctx.lineTo(-6, -22); ctx.lineTo(6, -2); ctx.lineTo(16, -14); ctx.lineTo(34, 24); ctx.closePath(); ctx.fill(); }
    else if (k === 1) { ctx.lineWidth = 9; ctx.strokeStyle = b[2]; ctx.beginPath(); ctx.arc(0, 0, 22, 0.6, 5.7); ctx.stroke(); }
    else if (k === 2) { ctx.fillRect(-24, -24, 20, 48); ctx.fillRect(4, -24, 20, 20); ctx.fillRect(4, 4, 20, 20); }
    else { ctx.beginPath(); ctx.moveTo(-26, 0); ctx.lineTo(0, -26); ctx.lineTo(26, 0); ctx.lineTo(0, 26); ctx.closePath(); ctx.fill(); }
    ctx.restore();
    fit(ctx, b[0], b[3], b[4], CW - 150, 74);
    ctx.fillText(b[0], x + 62 + (CW - 62) / 2 - 8, y + CH / 2 + 4);
  });
  // circuit banner
  let y = 4 * CH;
  ctx.fillStyle = '#101a30'; ctx.fillRect(0, y, W, CH);
  ctx.fillStyle = '#ff6a45'; ctx.fillRect(0, y + CH - 12, W, 12);
  ctx.fillStyle = '#f2efe8';
  fit(ctx, text.banner, 800, 125, W - 300, 78);
  ctx.fillText(text.banner, W / 2, y + CH / 2 - 4);
  // wordmark banner
  y = 5 * CH;
  ctx.fillStyle = '#f2efe8'; ctx.fillRect(0, y, W, CH);
  ctx.fillStyle = '#ff6a45'; ctx.fillRect(0, y + CH / 2 + 34, W, 6);
  ctx.fillStyle = '#101a30';
  const title = text.wordmark;
  fit(ctx, title, 900, 125, W - 200, 64);
  ctx.fillText(title, W / 2, y + CH / 2 - 8);
  // distance boards
  y = 6 * CH;
  ['200', '100', '50'].forEach((t, i) => {
    ctx.fillStyle = '#f2efe8'; ctx.fillRect(i * CH, y, CH, CH);
    ctx.fillStyle = '#101a30'; ctx.fillRect(i * CH + 6, y + 6, CH - 12, CH - 12);
    ctx.fillStyle = '#f2efe8';
    fit(ctx, t, 800, 75, CH - 30, 80);
    ctx.fillText(t, i * CH + CH / 2, y + CH / 2 + 4);
  });
  ctx.fillRect(3 * CH, y, 36, CH);      // the last board's rim goes on into the spare strip, so its edge stays light in the small levels

  // Use the spare cells beside the braking boards and below them. The
  // pit fascia, garage numbers and livery share an entry list.
  for (let i = 0; i < TEAMS.length; i++) {
    const team = TEAMS[i];
    const x = (i % 5) * 408, y = 7 * CH + Math.floor(i / 5) * 64;
    ctx.fillStyle = '#111820'; ctx.fillRect(x, y, 408, 64);
    ctx.fillStyle = team.primary; ctx.fillRect(x + 5, y + 6, 16, 52);
    ctx.fillStyle = team.accent; ctx.fillRect(x + 23, y + 6, 6, 52);
    const title = team.name.toUpperCase();
    fit(ctx, title, 800, 87, 344, 37);
    ctx.fillStyle = '#f6f4ef'; ctx.fillText(title, x + 216, y + 34);
    team.numbers.forEach((number, j) => {
      const px = 420 + 80 * (i * 2 + j), py = 6 * CH + 24;
      ctx.fillStyle = team.primary; ctx.fillRect(px, py, 80, 80);
      ctx.fillStyle = '#f5f2ec'; ctx.fillRect(px + 8, py + 8, 64, 64);
      ctx.fillStyle = '#151921'; fit(ctx, String(number), 900, 75, 61, 64);
      ctx.fillText(String(number), px + 40, py + 43);
    });
  }

  const d = gpu.device, format = 'rgba8unorm-srgb';
  const tex = d.createTexture({ label: 'signs', size: [W, H], format, mipLevelCount: mipCount(W, H) - 2, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
  d.queue.copyExternalImageToTexture({ source: cv }, { texture: tex }, [W, H]);
  // Averaged as light on the GPU, not as sRGB on the canvas: a far board keeps the brightness of its lettering.
  const pipeline = await fullscreenPipeline('sign-mip', WGSL_DOWN_COLOR, [{ format }]);
  const enc = d.createCommandEncoder({ label: 'signs' });
  downsampleMips(enc, tex, pipeline, 0, 'sign-mip');
  d.queue.submit([enc.finish()]);
  return tex;
}

export { SIGNS, createSignAtlas };
