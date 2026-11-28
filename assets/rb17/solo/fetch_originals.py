"""Retrieve the RB17 publisher assets listed in reference-sources.json."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time_ns
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


MANIFEST = Path(__file__).with_name("reference-sources.json")
CHUNK_SIZE = 1024 * 1024


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as asset:
        for chunk in iter(lambda: asset.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(source, root):
    destination = root / source["path"]
    expected_hash = source["sha256"]
    if destination.is_file() and sha256_file(destination) == expected_hash:
        print(f"Verified {source['path']}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    urls = [source["url"]]
    if source.get("refreshPublisherCache"):
        # Goodwood's CDN sometimes recompresses a cached copy at the same
        # dimensions. A fresh origin request can retrieve the original JPEG.
        parts = urlsplit(source["url"])
        query = "&".join(filter(None, (parts.query, f"_original={time_ns()}")))
        urls.append(urlunsplit(parts._replace(query=query)))
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as asset:
            temporary = Path(asset.name)
            for url in urls:
                request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
                digest = hashlib.sha256()
                asset.seek(0)
                asset.truncate()
                with urlopen(request, timeout=30) as response:
                    for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                        digest.update(chunk)
                        asset.write(chunk)
                if digest.hexdigest() == expected_hash:
                    break
            else:
                raise ValueError("Publisher bytes differ from the recorded SHA-256")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Downloaded {source['path']}")


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", type=Path, help="Directory to receive references/")
    parser.add_argument("--group", choices=manifest["groups"], action="append", help="Download this group. Repeat for multiple groups.")
    args = parser.parse_args()

    failures = 0
    for source in manifest["sources"]:
        if args.group and source["group"] not in args.group:
            continue
        try:
            fetch(source, args.project_root)
        except (OSError, URLError, ValueError) as error:
            print(f"Could not retrieve {source['path']}: {error}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
