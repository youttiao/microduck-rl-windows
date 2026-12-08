#!/usr/bin/env python3
"""Measure v1's EARLY training trajectory with the same gate the night uses.

The other session measures v1 at 800 / 1800 / 2800 / 3600 / 4499 iterations
(`D:\\duck\\runs\\measure_v1_trajectory.py`). Those points answer "did the ramp
reward eventually fix the weak side?" — but the early-stop decision is about
it 300 to it 700, and v1 has no numbers there yet.

So: measure v1 at 100 / 300 / 500 / 700 with the same gate, the same CPU
export and the same seed, and write them in the SAME shape as the other
session's file, so the two tables can be read side by side.

    python D:\\duck\\share\\tools\\measure_v1_early.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

DUCK = Path("D:/duck")
PY = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
GATE = DUCK / "share" / "tools" / "flamingo_side_gate.py"
V1_RUN = (DUCK / "repos" / "microduck_rl" / "logs" / "rsl_rl" /
          "flamingocyclehard_flat_hd1910" / "2026-12-08_00-52-11_flamingocyclehard_flat_hd1910")
OUT = DUCK / "share" / "flamingo_v1_trajectory_early.json"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"

#: The early points; the other session covers the late ones.
POINTS = [100, 300, 500, 700]


def main() -> int:
    out: dict = {}
    for iters in POINTS:
        ckpt = V1_RUN / f"model_{iters}.pt"
        if not ckpt.is_file():
            print(f"no checkpoint at {iters}")
            continue
        tmp = DUCK / "share" / f"flamingo_v1_early_it{iters}.json"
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
            "run_dir": str(V1_RUN),
            "measured_at": datetime.now().isoformat(timespec="seconds"),
        }
        print(f"  best {data.get('best_mean_mm')} mm · worst {data.get('worst_mean_mm')} mm "
              f"· right {(sides.get('right_stance') or {}).get('mean_mm')} mm "
              f"· left {(sides.get('left_stance') or {}).get('mean_mm')} mm", flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
