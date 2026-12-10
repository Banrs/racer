"""netgate.py: the ONE way every workstream in this session touches the network (shared across processes).

  python3 netgate.py get  <url> <outfile>        download (binary) -> prints 'ok <bytes>'
  python3 netgate.py json <url>                  print the JSON body
  python3 netgate.py ytdlp <yt-dlp args...>      run yt-dlp under the global video lock (Dailymotion only)
  python3 netgate.py status                      per-host state
  python3 netgate.py stream <url> <outfile>      large download streamed to disk, resumable (HTTP Range), atomic
                                                 rename on completion -> prints 'ok <bytes>' (skips if outfile exists)

Rules it enforces (so parallel agents cannot rate-limit us again):
  - one request at a time per host (fcntl lock), and a minimum gap per host (MIN_GAP, default 1.5 s);
  - 429/503: wait Retry-After (at least 30 s), then retry once; 3 consecutive 429/503 for a host trip a
    30-minute breaker recorded in the state file: every process then refuses that host (exit 3, 'HOST BLOCKED');
  - hosts in REFUSED are never contacted (Wikimedia is rate-limiting this shared egress IP; YouTube's bot check);
  - one yt-dlp at a time for the whole session, rate-limited to 3 MB/s.
Do not work around a refusal: report it.
"""
import fcntl, json, os, subprocess, sys, time, urllib.parse, urllib.request
DIR = os.path.dirname(os.path.abspath(__file__))
UA = 'CircuitGeometryResearch/1.0 (low-volume research)'
REFUSED = ('wikimedia.org', 'wikipedia.org', 'youtube.com', 'googlevideo.com', 'ytimg.com', 'youtu.be')
MIN_GAP = {'graph.mapillary.com': 1.0, 'api.dailymotion.com': 1.5}
DEFAULT_GAP = 1.5
BREAK_AFTER, BREAK_S = 3, 1800


def host_of(url):
    return urllib.parse.urlsplit(url).hostname or ''


def locked(name):
    f = open(os.path.join(DIR, f'.lock_{name}'), 'a+')
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def state(h, upd=None):
    p = os.path.join(DIR, 'state.json')
    with locked('state'):
        s = json.load(open(p)) if os.path.exists(p) else {}
        if upd is not None:
            s[h] = {**s.get(h, {}), **upd}
            json.dump(s, open(p, 'w'), indent=1)
        return s.get(h, {}) if h else s


def fetch(url, binary=True, headers=None, data=None, timeout=120):
    """Body of url (GET, or POST when data bytes are given), under the per-host lock, gap and breaker."""
    h = host_of(url)
    if any(h == r or h.endswith('.' + r) for r in REFUSED):
        sys.exit(f'REFUSED host {h}: not to be used in this session (see netgate.py)')
    with locked(h):
        for attempt in range(2):
            st = state(h)
            if st.get('blocked_until', 0) > time.time():
                sys.exit(f'HOST BLOCKED {h} until {time.ctime(st["blocked_until"])}: stop using it, report it')
            gap = MIN_GAP.get(h, DEFAULT_GAP) - (time.time() - st.get('last', 0))
            if gap > 0:
                time.sleep(gap)
            try:
                req = urllib.request.Request(url, data, headers={'User-Agent': UA, **(headers or {})})
                r = urllib.request.urlopen(req, timeout=timeout)
                body = r.read()
                state(h, {'last': time.time(), 'fails': 0})
                return body
            except urllib.error.HTTPError as e:
                state(h, {'last': time.time()})
                if e.code in (429, 503):
                    n = state(h).get('fails', 0) + 1
                    upd = {'fails': n}
                    if n >= BREAK_AFTER:
                        upd['blocked_until'] = time.time() + BREAK_S
                    state(h, upd)
                    if attempt == 0 and n < BREAK_AFTER:
                        time.sleep(max(30, int(e.headers.get('Retry-After') or 0)))
                        continue
                    sys.exit(f'RATE LIMITED {h} ({e.code}, {n} in a row): back off, do not retry in a loop')
                raise


def stream(url, out, chunk=1 << 20):
    """Stream a large file to `out` under the same per-host lock, gap and 429/503 rules; resume a .part file."""
    if os.path.exists(out):
        print('ok', os.path.getsize(out), '(cached)'); return
    h = host_of(url)
    if any(h == r or h.endswith('.' + r) for r in REFUSED):
        sys.exit(f'REFUSED host {h}: not to be used in this session (see netgate.py)')
    part = out + '.part'
    with locked(h):
        for attempt in range(4):
            st = state(h)
            if st.get('blocked_until', 0) > time.time():
                sys.exit(f'HOST BLOCKED {h} until {time.ctime(st["blocked_until"])}: stop using it, report it')
            gap = MIN_GAP.get(h, DEFAULT_GAP) - (time.time() - st.get('last', 0))
            if gap > 0:
                time.sleep(gap)
            have = os.path.getsize(part) if os.path.exists(part) else 0
            hdr = {'User-Agent': UA}
            if have:
                hdr['Range'] = f'bytes={have}-'
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=300)
                mode = 'ab' if (have and r.status == 206) else 'wb'
                with open(part, mode) as f:
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
                state(h, {'last': time.time(), 'fails': 0})
                os.replace(part, out); print('ok', os.path.getsize(out)); return
            except urllib.error.HTTPError as e:
                state(h, {'last': time.time()})
                if e.code in (429, 503):
                    n = state(h).get('fails', 0) + 1
                    upd = {'fails': n}
                    if n >= BREAK_AFTER:
                        upd['blocked_until'] = time.time() + BREAK_S
                    state(h, upd)
                    if n < BREAK_AFTER:
                        time.sleep(max(30, int(e.headers.get('Retry-After') or 0))); continue
                    sys.exit(f'RATE LIMITED {h} ({e.code}, {n} in a row): back off, do not retry in a loop')
                raise
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                state(h, {'last': time.time()})
                print('network error, resuming:', e, file=sys.stderr); time.sleep(10 * (attempt + 1))
        sys.exit(f'FAILED {url} after retries (partial kept at {part})')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'get':
        b = fetch(sys.argv[2]); open(sys.argv[3], 'wb').write(b); print('ok', len(b))
    elif cmd == 'json':
        print(fetch(sys.argv[2]).decode())
    elif cmd == 'ytdlp':
        args = sys.argv[2:]
        if any(any(r in a for r in REFUSED) for a in args):
            sys.exit('REFUSED: yt-dlp only for Dailymotion here')
        with locked('ytdlp'):
            sys.exit(subprocess.call(['yt-dlp', '--limit-rate', '3M', '--sleep-requests', '1', *args]))
    elif cmd == 'stream':
        stream(sys.argv[2], sys.argv[3])
    elif cmd == 'status':
        print(json.dumps(state(None), indent=1))
