"""Measure the v2 run with the long-sampled (random command) instrument.

The other session runs the same script with the same tag for the early
points, and both of us write into the same file. Two runs at the same time
would each read the file, add their own point and write it back -- and the
second one would drop the first one's point. So this wrapper:

* waits when the file was touched a moment ago -- that means someone else is
  measuring right now;
* measures only the points the other session is not measuring;
* checks afterwards that the points which were already in the file are still
  in it, and says so when they are not.

    python D:\\duck\\setup\\run_flamingo_long_sample.py
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

DUCK = pathlib.Path("D:/duck")
RL_PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
MEASURE = DUCK / "runs" / "measure_trajectory_verdict.py"
FAMILY = (DUCK / "repos" / "microduck_rl" / "logs" / "rsl_rl" /
           "flamingocyclehard_flat_hd1910")
TAG = "v2-ramp"
OUT = DUCK / "share" / f"flamingo_{TAG}_trajectory_verdict.json"
LOG = DUCK / "logs" / "night" / "v2_long_sample.log"

#: The points the other session measures; this script leaves them alone.
OTHERS = (700, 800)
#: The points this script measures.
MINE = "1800,2800,3600,4499"
#: A file touched within this many seconds means someone else is measuring.
BUSY_SECONDS = 180


def stamp(message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(line + "\n")


def read_points() -> dict:
    if not OUT.is_file():
        return {}
    try:
        return json.loads(OUT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def newest_run_dir() -> pathlib.Path | None:
    """The run directory the training is writing to RIGHT NOW.

    A run that is resumed writes its checkpoints into a NEW directory: the
    13:08 restart of the 10:29 run put model_1900 and everything after it
    into `2026-12-08_13-08-47_...`, so the old directory stops at model_1900
    and it2800/it3600/it4499 are not in it. The directory therefore cannot be
    written down -- it is the newest one in the family that has checkpoints.
    """
    if not FAMILY.is_dir():
        return None
    runs = [d for d in FAMILY.iterdir() if d.is_dir() and list(d.glob("model_*.pt"))]
    if not runs:
        return None
    runs.sort(key=lambda d: d.stat().st_mtime)
    return runs[-1]


def main() -> int:
    run_dir = newest_run_dir()
    if run_dir is None:
        stamp(f"no run directory under {FAMILY}")
        return 1
    stamp(f"the run directory is {run_dir}")
    if OUT.is_file() and time.time() - OUT.stat().st_mtime < BUSY_SECONDS:
        stamp("the file was just written; someone else is measuring right now")
        return 0

    before = read_points()
    stamp(f"points already in the file: {sorted(before)}")

    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    argv = [str(RL_PYTHON), str(MEASURE), "--run-dir", str(run_dir), "--tag", TAG,
            "--iters", MINE, "--seconds", "120"]
    stamp("$ " + " ".join(argv))
    done = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=7200)
    for line in ((done.stdout or "") + (done.stderr or "")).strip().splitlines()[-30:]:
        stamp(line)

    after = read_points()
    stamp(f"points in the file now: {sorted(after)}")
    lost = sorted(set(before) - set(after))
    if lost:
        stamp(f"!! the points {lost} that were in the file before are gone")
    for point in sorted(after, key=lambda p: int(p)):
        row = after[point]
        sides = row.get("per_side") or {}
        stamp(f"  it {point}: single support {row.get('correct_single_support_pct')}% · "
              f"both down {row.get('both_down_while_asked_pct')}% · "
              + " · ".join(f"{name} {(sides.get(name) or {}).get('mean_swing_clearance_mm')} mm"
                           for name in sides))
    return done.returncode


if __name__ == "__main__":
    sys.exit(main())
