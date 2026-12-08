#!/usr/bin/env python3
"""Measure v1's TRAINING TRAJECTORY with the same gate the night uses.

The question the early-stop decision needs an answer to: if the ramp reward
were not going to fix the weak side, would the intermediate checkpoints say so?
The only way to know is to measure the run that did NOT have the fix the same
way, at the same iteration counts.

    python measure_v1_trajectory.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

DUCK = Path("D:/duck")
PY = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
GATE = DUCK / "share" / "tools" / "flamingo_side_gate.py"
V1_RUN = (DUCK / "repos" / "microduck_rl" / "logs" / "rsl_rl" /
          "flamingocyclehard_flat_hd1910" / "2026-12-08_00-52-11_flamingocyclehard_flat_hd1910")
OUT = DUCK / "share" / "flamingo_v1_trajectory.json"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"

#: the iteration counts to compare against
POINTS = [800, 1800, 2800, 3600, 4499]


def main() -> int:
    out: dict = {}
    for iters in POINTS:
        ckpt = V1_RUN / f"model_{iters}.pt"
        if not ckpt.is_file():
            print(f"no checkpoint at {iters}")
            continue
        tmp = DUCK / "share" / f"flamingo_v1_it{iters}.json"
        env = dict(os.environ)
        env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
        print(f"=== v1 at {iters} iterations ===", flush=True)
        proc = subprocess.run([str(PY), str(GATE), "--task", TASK,
                               "--checkpoint", str(ckpt), "--json", str(tmp)],
                              cwd=str(DUCK / "repos" / "microduck_rl"), env=env,
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=1800)
        if proc.returncode not in (0, 1):
            print(f"  gate exit {proc.returncode}: "
                  f"{(proc.stderr or '').strip().splitlines()[-1:]}")
            continue
        try:
            data = json.loads(tmp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"  could not read the result ({exc})")
            continue
        sides = data.get("sides") or {}
        out[str(iters)] = {
            "best_mean_mm": data.get("best_mean_mm"),
            "worst_mean_mm": data.get("worst_mean_mm"),
            "right_stance_mean_mm": (sides.get("right_stance") or {}).get("mean_mm"),
            "left_stance_mean_mm": (sides.get("left_stance") or {}).get("mean_mm"),
            "right_max_mm": (sides.get("right_stance") or {}).get("max_mm"),
            "left_max_mm": (sides.get("left_stance") or {}).get("max_mm"),
        }
        print(f"  best {data.get('best_mean_mm')} mm · worst {data.get('worst_mean_mm')} mm "
              f"· right {(sides.get('right_stance') or {}).get('mean_mm')} mm "
              f"· left {(sides.get('left_stance') or {}).get('mean_mm')} mm", flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
