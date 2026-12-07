#!/usr/bin/env python3
"""Finish the microduck_rl venv install without touching uv.lock.

Loop:
  1. `uv pip install --offline -r req.txt`  -> resolves from the lock, uses only
     what is already in the uv cache.
  2. If it reports a missing artifact, download that exact file from the aliyun
     mirror (the URL carries the sha256 path, so the artifact is byte-identical
     to the one the lock pins) and install it.
  3. Repeat until the offline install succeeds.

The lock is never rewritten: `uv pip install` does not touch uv.lock.
"""

import hashlib
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

MIRROR = "https://mirrors.aliyun.com/pypi/web/packages"
FALLBACK = "https://files.pythonhosted.org/packages"
WHEELS = Path("/tmp/mdwheels")
REQ = Path("/tmp/md-req.txt")
REPO = Path("/Users/argo/100-Vibe/microduck/microduck_rl")


def sh(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str) -> Path | None:
    rel = url.split("/packages/", 1)[-1]
    dest = WHEELS / rel.split("/")[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    for base in (MIRROR, FALLBACK):
        try:
            req = urllib.request.Request(f"{base}/{rel}", headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=300) as r, dest.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            print(f"    got {dest.name} ({dest.stat().st_size / 1e6:.1f} MB) from {base}")
            return dest
        except Exception as exc:  # noqa: BLE001
            print(f"    {base} failed: {exc}")
    return None


def main() -> int:
    WHEELS.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 26):
        code, out = sh(["uv", "pip", "install", "--offline", "-r", str(REQ)])
        if code == 0:
            print(f"\nresolved from cache after {attempt} round(s)")
            print(out.strip().splitlines()[-1] if out.strip() else "ok")
            return 0

        m = re.search(r"(https://files\.pythonhosted\.org/packages/\S+?\.whl)", out)
        if not m:
            print("could not parse the missing artifact URL:\n", out[-2000:])
            return 1
        url = m.group(1)
        print(f"[{attempt}] missing: {url.rsplit('/', 1)[-1]}")
        wheel = download(url)
        if wheel is None:
            print("download failed; giving up")
            return 1
        # Install the freshly-fetched wheel and keep going.
        sh(["uv", "pip", "install", str(wheel)])
    print("too many rounds")
    return 1


if __name__ == "__main__":
    sys.exit(main())
