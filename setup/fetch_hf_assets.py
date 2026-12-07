"""Fetch the official MicroDuck model assets from HuggingFace (macOS / any OS).

Usage:
    python fetch_hf_assets.py --out ~/100-Vibe/microduck/data/hf

Pulls two things:
  - pollen-robotics/microduck-policies  : the official ONNX policies + manifest.json
  - pollen-robotics/microduck-training : the training bundles (.pt checkpoint +
    wandb config + provenance), used for warm-starting

Then verifies every training bundle's SHA256 against the `checkpoint_sha256`
recorded in its own bundle.json -- a mismatch is reported, not silently ignored.

This is the Python counterpart of the Windows `fetch_hf_assets.ps1`; same assets,
same verification, no PowerShell.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

try:
    from huggingface_hub import snapshot_download
except ImportError:  # pragma: no cover
    print("huggingface_hub is required: pip install huggingface_hub", file=sys.stderr)
    sys.exit(1)

REPOS = [
    ("pollen-robotics/microduck-policies", "microduck-policies"),
    ("pollen-robotics/microduck-training", "microduck-training"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/100-Vibe/microduck/data/hf", help="destination root")
    args = ap.parse_args()

    base = Path(args.out).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)

    for repo, subdir in REPOS:
        dest = base / subdir
        print(f"=== {repo} -> {dest} ===", flush=True)
        try:
            snapshot_download(repo_id=repo, local_dir=str(dest), repo_type="model")
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {repo}: {exc}", file=sys.stderr)
            continue
        files = [p for p in dest.rglob("*") if p.is_file() and ".cache" not in p.parts]
        print(f"  {len(files)} file(s)")

    # ------------------------------------------------------------ verify
    print("\n=== verifying training bundle SHA256 ===")
    tr_dir = base / "microduck-training" / "bundles"
    checked = bad = 0
    if tr_dir.is_dir():
        for exp_dir in sorted(tr_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            for bundle_dir in sorted(exp_dir.iterdir()):
                bundle_json = bundle_dir / "bundle.json"
                if not bundle_json.is_file():
                    continue
                try:
                    meta = json.loads(bundle_json.read_text(encoding="utf-8"))
                except Exception as exc:  # noqa: BLE001
                    print(f"  UNREADABLE {exp_dir.name}/{bundle_dir.name}: {exc}")
                    continue
                expected = meta.get("checkpoint_sha256")
                pts = sorted(bundle_dir.glob("model_*.pt"))
                if not expected or not pts:
                    continue
                actual = sha256(pts[0])
                checked += 1
                if actual == expected:
                    print(f"  MATCH    {exp_dir.name}/{bundle_dir.name}")
                else:
                    bad += 1
                    print(f"  MISMATCH {exp_dir.name}/{bundle_dir.name}")
                    print(f"           expected {expected}")
                    print(f"           actual   {actual}")
    else:
        print(f"  (no bundles dir at {tr_dir})")

    print(f"\nverified {checked} bundle(s), {bad} mismatch(es)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
