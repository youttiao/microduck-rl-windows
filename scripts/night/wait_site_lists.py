#!/usr/bin/env python3
"""Wait until the site lists a policy we published.

The catalogue is rebuilt every 15 minutes on the server, so a policy that is
on the Hub takes up to a quarter of an hour to show up. This polls the
catalogue API until the policy is there (or the wait runs out) and prints
what the site says about it — including the `variants` list, which is how the
site links the same policy trained for two different servos.

    python wait_site_lists.py --repo youttiao/microduck-expressive-cmu43t01walk-hd1910 --timeout 1500
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

SITE = "https://microduck.20231114.xyz"


def catalogue(servo: str = "hd1910") -> list[dict]:
    url = f"{SITE}/api/catalogue?servo={servo}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload.get("policies", [])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--timeout", type=float, default=1500.0)
    args = ap.parse_args(argv)

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        try:
            policies = catalogue()
        except Exception as exc:  # noqa: BLE001
            print(f"the catalogue did not answer ({exc}); retrying")
            time.sleep(30)
            continue
        for p in policies:
            if p.get("repo") == args.repo:
                print(f"\n=== the site now lists {args.repo} ===")
                print(json.dumps(p, ensure_ascii=False, indent=2))
                # The pair: the same policy for the other servo.
                for other in catalogue(servo="xl330"):
                    if other.get("repo") == args.repo:
                        continue
                    if other.get("name", "").replace("-xl330", "") == \
                            p.get("name", "").replace("-hd1910", ""):
                        print(f"\n=== its XL330 twin: {other['repo']} ===")
                        print(json.dumps({k: other.get(k) for k in
                                          ("repo", "name", "servos", "variants", "class",
                                           "slot", "duration_s")}, ensure_ascii=False, indent=2))
                return 0
        print(f"not in the catalogue yet ({time.strftime('%H:%M:%S')})")
        time.sleep(45)
    print(f"timed out after {args.timeout:.0f}s")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
