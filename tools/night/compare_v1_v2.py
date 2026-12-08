#!/usr/bin/env python3
"""v1 and v2 side by side, iteration by iteration.

Two runs, same task, same network, same seed:

* v1 — the 12-08 night run: push 0 until it 750, in_pose 0.6 until it 900, then
  the push/in_pose schedule that ended with the weak side at 9.8 mm;
* v2 — the 12-08 daytime run (ramp reward, no push, in_pose 0.4 from the start).

⚠ The two are NOT on the same reward scale: v1's first 900 iterations ran with
in_pose 0.6 (the pose is reached and held more often, which is easier), v2 runs
at 0.4 the whole way. So the reward column is a hint, not a verdict — the
per-side clearance from the gate is the comparison that decides.

    python D:\\duck\\share\\tools\\compare_v1_v2.py
"""
from __future__ import annotations

import pathlib
import re
import statistics
import sys

TERMS = ("swing_foot_clear", "commanded_support", "pose_track", "gravity_track")
LOGS = {
    "v1": pathlib.Path(r"D:\duck\logs\night\20261208-0051_001_Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910.log"),
    "v2": pathlib.Path(r"D:\duck\logs\night\20261208-1028_001_Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910.log"),
}
BUCKET = 50


def parse(path: pathlib.Path) -> list[dict]:
    rows: list[dict] = []
    cur = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"Learning iteration (\d+)/(\d+)", line)
        if m:
            if cur:
                rows.append(cur)
            cur = {"it": int(m.group(1)), "terms": {}}
            continue
        if cur is None:
            continue
        m = re.search(r"Mean reward:\s*(-?[\d.]+)", line)
        if m:
            cur["reward"] = float(m.group(1))
            continue
        m = re.search(r"Episode_Termination/fell_over:\s*(-?[\d.]+)", line)
        if m:
            cur["fell"] = float(m.group(1))
            continue
        m = re.search(r"Episode_Reward/([A-Za-z_]+):\s*(-?[\d.]+)", line)
        if m:
            cur["terms"][m.group(1)] = float(m.group(2))
    if cur:
        rows.append(cur)
    return rows


def bucket_mean(rows: list[dict], lo: int, hi: int) -> dict | None:
    g = [r for r in rows if lo <= r["it"] <= hi and "reward" in r]
    if not g:
        return None
    out = {"n": len(g),
           "reward": statistics.mean(r["reward"] for r in g),
           "fell": statistics.mean(r.get("fell", 0.0) for r in g)}
    for t in TERMS:
        vals = [r["terms"][t] for r in g if t in r["terms"]]
        out[t] = statistics.mean(vals) if vals else float("nan")
    return out


def main() -> int:
    data = {k: parse(p) for k, p in LOGS.items()}
    for k, rows in data.items():
        if rows:
            print(f"{k}: {len(rows)} iterations logged, last it {rows[-1]['it']}")
        else:
            print(f"{k}: nothing parsed from {LOGS[k]}")
    print()

    head = (f"{'iters':>10} | {'v1 reward':>9} {'v1 fell':>8} {'v1 swing':>9} "
            f"| {'v2 reward':>9} {'v2 fell':>8} {'v2 swing':>9}")
    print(head)
    print("-" * len(head))

    last = max((r["it"] for r in data["v2"] if "reward" in r), default=0)
    for lo in range(0, last, BUCKET):
        hi = lo + BUCKET - 1
        a = bucket_mean(data["v1"], lo, hi)
        b = bucket_mean(data["v2"], lo, hi)
        if not a or not b:
            continue
        print(f"{lo:>4}-{hi:<5} | {a['reward']:>9.2f} {a['fell']:>8.2f} "
              f"{a['swing_foot_clear']:>9.4f} "
              f"| {b['reward']:>9.2f} {b['fell']:>8.2f} {b['swing_foot_clear']:>9.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
