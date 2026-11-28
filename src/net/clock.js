// The server's clock as seen from a browser, from ping / pong pairs (as NTP does): offset = server - local, taken
// from the recent sample with the shortest round trip (the least queueing, so the most symmetric).
const KEEP = 16;

class Clock {
  constructor(now = () => performance.now()) {
    this.now = now;
    this.samples = [];
    this.offset = 0;      // ms
    this.rtt = 0;         // ms, best recent round trip
    this.jitter = 0;      // ms, mean deviation of recent round trips from the best
  }

  // sent / received: local ms around a ping; server: the server's ms when it answered
  sample(sent, server, received = this.now()) {
    const rtt = Math.max(0, received - sent);
    this.samples.push({ rtt, offset: server - (sent + received) / 2 });
    if (this.samples.length > KEEP) this.samples.shift();
    let best = this.samples[0];
    for (const s of this.samples) if (s.rtt < best.rtt) best = s;
    this.offset = best.offset; this.rtt = best.rtt;
    this.jitter = this.samples.reduce((a, s) => a + s.rtt - best.rtt, 0) / this.samples.length;
  }

  get synced() { return this.samples.length >= 3; }
  serverNow() { return this.now() + this.offset; }
}

export { Clock };
