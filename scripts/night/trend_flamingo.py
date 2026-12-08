#!/usr/bin/env python3
"""Pull the reward / termination trend out of an rsl_rl training log.

The console log prints one block per iteration; the numbers we care about are
``Episode_Termination/fell_over``, ``Episode_Reward/...`` and ``Train/mean_reward``.
Prints them every N iterations so a 4500-iteration run can be read at a glance.
"""
from __future__ import annotations

import re
import sys

KEYS = [
    "Train/mean_reward",
    "Episode_Termination/fell_over",
    "Episode_Termination/time_out",
    "Episode_Reward/commanded_support",
    "Episode_Reward/swing_foot_clear",
    "Episode_Reward/swing_foot_contact",
    "Episode_Reward/pose_track",
]


def main(path: str, every: int = 250) -> int:
    iter_re = re.compile(r"Learning iteration (\d+)/(\d+)")
    cur: dict[str, float] = {}
    cur_it = 0
    total = 0
    last_it = 0
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = iter_re.search(line)
        if m:
            total = int(m.group(2))
            # The metrics block of the PREVIOUS iteration is now complete.
            if cur_it and (cur_it % every == 0 or cur_it == total):
                out.append({"it": cur_it, **cur})
            cur_it = int(m.group(1))
            last_it = cur_it
            cur = {}
            continue
        for key in KEYS:
            if key in line:
                try:
                    cur[key.split("/")[-1]] = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
    if not out:
        print("no iterations found in", path)
        return 1
    header = ["it"] + [k.split("/")[-1] for k in KEYS]
    print(" | ".join(f"{h:>22}" for h in header))
    for row in out:
        print(" | ".join(f"{row.get(h, float('nan')):>22}" for h in header))
    print(f"\nlast iteration seen: {last_it}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 250))
