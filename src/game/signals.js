// The order in which geometry is built differs from the order drivers pass the panels.
// Keep both. Each panel has two bits in View.signals, including in mirrors and ray hits.
const flags = ['', 'GREEN', 'YELLOW', 'DOUBLE YELLOW'];

class RaceControl {
  constructor(posts = []) {
    if (posts.length > 128) throw new RangeError('More than 128 marshal light panels');
    this.stations = posts.map((s, id) => ({ s, id })).sort((a, b) => a.s - b.s);
    this.words = new Uint32Array(8);
    this.lights = new Uint8Array(posts.length);
    this.away = 0;
    this.road = {};
    this.greenUntil = new Float64Array(posts.length);
  }

  // Last panel passed, including the sector straddling the timing line.
  sector(s) {
    const p = this.stations;
    let i = p.length;
    while (i && s < p[i - 1].s) --i;
    return (i || p.length) - 1;
  }

  // FIA Appendix H §2.5.5. Warn upstream of an obstruction (two posts if the
  // approach is short), clear at the first safe post. Multiple zones may overlap.
  update({ cars, player, track, time, phase }) {
    const { stations, lights, words, greenUntil } = this, n = stations.length;
    words.fill(0);
    if (phase !== 'racing' || !n) return player.finished ? 'FINISH' : '';
    lights.fill(0);
    let blue = false;
    for (const c of cars) {
      if (c.outside || c.finished || c.disqualified || c.ghost > 0 || (c.runner && c.runner.state !== 'away')) continue;
      // The network clamps lateral offset and omits top-speed history.
      if (c.remote && c.speed > 20) this.away |= 1 << c.index;
      if (c.speed < 6 && (c.topSpeed > 20 || (this.away & (1 << c.index)))) {
        const f = track.frame(c.s, this.road);
        const d = c.remote ? (c.pos[0] - f.x) * f.lx + (c.pos[2] - f.z) * f.lz : c.d;
        // Reuse the AI's projected half-width. A sideways car can block a
        // lane even when its centre is on the verge of an asymmetric road.
        const edge = Math.abs(d - f.edgeShift) - f.hw - c.ai.across;
        if (edge > 2 || (edge > 0 && track.surveyRoad?.pitAt(c.pos[0], c.pos[2]))) continue;
        const i = this.sector(c.s), prev = (i || n) - 1, next = (i + 1) % n;
        const danger = edge < -c.p.width ? 3 : 2;
        if (track.wrapS(c.s - stations[i].s) < 135) lights[prev] = Math.max(lights[prev], danger);
        lights[i] = Math.max(lights[i], danger);
        lights[next] = Math.max(lights[next], 1);
      } else if (c !== player && c.raceDist > player.raceDist && c.speed > player.speed) {
        const gap = track.deltaS(c.s, player.s);
        if (gap > 0 && gap < Math.min(110, c.speed * 1.4)) blue = true;
      }
    }
    for (let i = 0; i < n; i++) {
      if (lights[i]) greenUntil[i] = time + 6;
      else if (time < 12 || time < greenUntil[i]) lights[i] = 1;
      const id = stations[i].id;
      words[id >> 4] |= lights[i] << (2 * (id & 15));
    }
    if (player.finished) return 'FINISH';
    const i = this.sector(player.s), next = (i + 1) % n;
    let signal = lights[i];
    // Advance the in-car warning by one second of travel on the approach.
    if (lights[next] >= 2 && track.wrapS(stations[next].s - player.s) < player.speed) signal = Math.max(signal, lights[next]);
    return blue && signal < 2 ? 'BLUE' : flags[signal];
  }
}
export { RaceControl };
