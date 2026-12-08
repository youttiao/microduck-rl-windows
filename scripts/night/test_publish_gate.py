#!/usr/bin/env python3
"""Try the publish gate on the measurements that already exist.

`finish_flamingo.py` decides whether the final flamingo goes on the Hub from the
measurement alone.  This runs that same decision function over the measurements
that are already on disk (the it800 snapshots, the online XL330 baseline and a
deliberately broken input) so the gate is known to behave before it is trusted
with the real weights.

    python test_publish_gate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from finish_flamingo import GATE, summarise  # noqa: E402

CASES = [
    ("hd1910 it800 (measured)",
     Path("D:/duck/share/flamingo_measure_hd1910_it800.json"),
     Path("D:/duck/share/flamingo_verdict_hd1910_it800.json")),
    ("xl330 baseline (online)",
     Path("D:/duck/share/flamingo_measure_xl330_published.json"),
     Path("D:/duck/share/flamingo_verdict_xl330_baseline.json")),
]


def main() -> int:
    print(f"gate limits: {GATE}\n")
    for label, stance_path, verdict_path in CASES:
        if not stance_path.is_file() or not verdict_path.is_file():
            print(f"[skip] {label}: missing {stance_path.name} / {verdict_path.name}")
            continue
        stance = json.loads(stance_path.read_text(encoding="utf-8"))
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        out = summarise(stance, verdict)
        gate = out["gate"]
        print(f"[{label}]")
        for name, side in out["sides"].items():
            print(f"    {name:<14} swing {side['swing_foot']:<5} foot · "
                  f"mean {side['mean_swing_clearance_mm']} mm · "
                  f"max {side['max_swing_clearance_mm']} mm · "
                  f"never off ground {side['swing_foot_never_left_ground_pct']}%")
        print(f"    fall rate {out['fall_rate_per_1000_steps']} · "
              f"single support {out['correct_single_support_pct']}% · "
              f"both planted {out['both_feet_planted_pct']}%")
        print(f"    gate: {'PASS' if gate['ok'] else 'FAIL ' + str(gate['reasons'])}")
        print(f"    description: {out['description']}\n")

    # A policy that falls over must be refused, whatever else it does.
    broken = json.loads(Path(CASES[0][2]).read_text(encoding="utf-8"))
    broken["stats"]["fall_rate_per_1000_steps"] = 9.0
    out = summarise({}, broken)
    print(f"[synthetic: falls over 9.0/1000] gate: "
          f"{'PASS (BUG!)' if out['gate']['ok'] else 'FAIL ' + str(out['gate']['reasons'])}")

    # The it800 HD-1910 policy lifts one foot properly and the other only
    # clears the floor by a centimetre.  That is NOT a reason to refuse it --
    # it is better than what is online -- but the description has to say so.
    it800 = json.loads(Path(CASES[0][2]).read_text(encoding="utf-8"))
    out = summarise({}, it800)
    print(f"[it800: 一边好一边差] gate: {'PASS' if out['gate']['ok'] else 'FAIL'} · "
          f"asymmetric={out['asymmetric']} · "
          f"weaker mean={out['gate']['weaker_side_mean_clearance_mm']} mm")
    print(f"    description: {out['description']}")
    if out["asymmetric"] != ("only stands properly on one side" in out["description"]):
        print("\nTHE ASYMMETRY IS NOT STATED IN THE DESCRIPTION (BUG!)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

