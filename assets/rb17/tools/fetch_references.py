"""Download Top Gear studio plates (001-016) and daylight Goodwood reference photos."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT / "references"
REFS.mkdir(parents=True, exist_ok=True)

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

URLS = {f"studio-{i:03d}.jpg": f"https://www.topgear.com/sites/default/files/2025/12/{i:03d}_0.jpg" for i in range(1, 17)}
URLS.update({
    "daylight-goodwood-403mm.jpg": "https://www.goodwood.com/globalassets/.road--racing/event-coverage/fos/2026/07-july/rb17-feature/rb17-interview-fos-26-1.jpg",
    "daylight-levolant-sidepod.jpg": "https://levolant.jp/wp-content/uploads/2026/07/RB17_09_LV_260728_Goodwood_FoS.jpg",
})

results = {}
for name, url in URLS.items():
    dest = REFS / name
    if dest.exists() and dest.stat().st_size > 10000:
        results[name] = {"status": "cached", "bytes": dest.stat().st_size}
        print("CACHED", name, dest.stat().st_size, flush=True)
        continue
    proc = subprocess.run(
        ["curl", "-fsSL", "--max-time", "45", "-A", UA, "-o", str(dest), url],
        capture_output=True, text=True,
    )
    if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 10000:
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        results[name] = {"status": "ok", "bytes": dest.stat().st_size, "sha256": sha, "url": url}
        print("OK", name, dest.stat().st_size, sha[:12], flush=True)
    else:
        if dest.exists():
            dest.unlink()
        results[name] = {"status": "error", "error": proc.stderr.strip(), "url": url}
        print("ERR", name, proc.stderr.strip(), flush=True)

(REFS / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")
