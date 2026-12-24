// The lettering on the drivers' suits and helmets, drawn with Canvas 2D: invented sponsors, the teams' names, the drivers'.
// One channel, how much ink covers each texel; the shader gives it its colour (render/people.js BADGE).
import { TEAMS, DRIVERS } from '../../game/teams.js';
import { gpu, mipCount } from '../../gpu/device.js';

const W = 1024, H = 512, MIPS = 7;
const SPONSORS = [['PICORA', 800], ['VELANT', 900], ['KRISTALP', 700], ['ALTIVO', 900], ['LUMIVA', 800], ['OREVO', 900], ['NIVALIS', 500], ['QUARZA', 800]];
// Rows of cells [first pixel row, columns, cell height]: sponsors, teams, drivers' names.
const BADGES = { width: W, height: H, sponsor: [0, 4, 64], team: [128, 2, 48], driver: [368, 5, 32] };

async function createBadges() {
  try { await Promise.race([document.fonts.load('800 64px Archivo'), new Promise((done) => setTimeout(done, 1500))]); } catch (e) { /* the system's fonts, then */ }
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  const x = canvas.getContext('2d');
  x.fillStyle = '#000'; x.fillRect(0, 0, W, H);
  x.fillStyle = '#fff'; x.textAlign = 'center'; x.textBaseline = 'middle';
  const row = ([top, columns, height], words) => words.forEach(([text, weight], i) => {
    const w = W / columns, fit = (size) => { x.font = `${weight} ${size}px Archivo, "Helvetica Neue", Arial, sans-serif`; return x.measureText(text).width; };
    try { x.fontStretch = 'expanded'; } catch (e) { /* older canvas */ }
    const size = height * 0.80, wide = fit(size);
    if (wide > w - 16) fit(size * (w - 16) / wide);
    x.fillText(text, (i % columns + 0.5) * w, top + (Math.floor(i / columns) + 0.53) * height);
  });
  row(BADGES.sponsor, SPONSORS);
  row(BADGES.team, TEAMS.map((t) => [t.name.toUpperCase(), 800]));
  row(BADGES.driver, DRIVERS.map(([code, name], i) => [i ? name.replace(/^\S+ /, '').toUpperCase() : code, 700]));

  const d = gpu.device, tex = d.createTexture({ label: 'badges', size: [W, H], format: 'r8unorm', mipLevelCount: Math.min(MIPS, mipCount(W, H)), usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
  let level = canvas;
  for (let m = 0; m < tex.mipLevelCount; m++) {
    if (m) {
      const half = document.createElement('canvas');
      half.width = W >> m; half.height = H >> m;
      const c = half.getContext('2d');
      c.imageSmoothingQuality = 'high'; c.drawImage(level, 0, 0, half.width, half.height);
      level = half;
    }
    d.queue.copyExternalImageToTexture({ source: level }, { texture: tex, mipLevel: m }, [W >> m, H >> m]);
  }
  return tex;
}

export { BADGES, createBadges };
