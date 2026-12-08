#!/usr/bin/env python3
"""What is already published under the `youttiao` account on the Hub?

The site pairs the two servo versions of a family by name, so a family only
shows as "two versions" when the XL330 one is on the Hub as well.  This lists
every repo of the account with its servo, read off the manifest.

    python check_hub_repos.py
"""
from __future__ import annotations

import json
import urllib.request

API = "https://huggingface.co/api/models?author=youttiao&limit=200"


def get_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "microduck-night"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    repos = get_json(API)
    rows: list[tuple[str, str, str]] = []
    for repo in repos:
        repo_id = repo.get("id") or repo.get("modelId") or ""
        if not repo_id:
            continue
        servo = "?"
        name = ""
        try:
            raw = get_json(f"https://huggingface.co/{repo_id}/raw/main/manifest.json")
            manifest = json.loads(raw if isinstance(raw, str) else json.dumps(raw))
            servo = str((manifest.get("robot") or {}).get("servos") or "-")
            name = str(manifest.get("name") or "")
        except Exception:  # noqa: BLE001 - a repo without a manifest is still worth listing
            pass
        rows.append((repo_id, servo, name))

    rows.sort()
    print(f"{len(rows)} repos under youttiao:\n")
    for repo_id, servo, name in rows:
        print(f"  {repo_id:<58} servo={servo:<8} name={name}")
    print()
    hd = [r for r in rows if r[1] == "hd1910"]
    print(f"{len(hd)} HD-1910 repos: {[r[0] for r in hd]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
