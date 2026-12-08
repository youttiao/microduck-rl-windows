#!/usr/bin/env python3
"""One place that knows how to measure a flamingo checkpoint.

Two instruments, because each answers a different question:

* **the hold** (`measure_hold_stances.py`): the duck starts on both feet, the
  command names one side, the duck holds it, comes back, and holds the other
  side. This is the robot's situation -- the daemon writes the posture flag
  to a duck that is standing -- and every frame in it belongs to a NAMED side.
  It gives the per-side posture: how high the swing foot got, whether the
  standing foot stayed on the floor, whether the swing foot stayed off it.

* **the long sample** (`measure_trajectory_verdict.py`): the task draws its
  own commands for 120 s. It gives the fall rate and how often the duck holds
  single support over a command distribution the policy was trained on.

The per-side NUMBERS come from the hold. They used to come from the long
sample, where the task's command zeroes the side half the time -- those
frames are not about a side, and averaging them into one made a working
stance read as 5 mm instead of 172 mm.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

DUCK = Path("D:/duck")
RUNS = DUCK / "runs"
RL = DUCK / "repos" / "microduck_rl"
RL_PY = RL / ".venv" / "Scripts" / "python.exe"
HOLD_DIR = DUCK / "share" / "hold"
ONNXDIR = DUCK / "logs" / "night" / "onnx" / "traj"
#: Every run of the flamingo cycle task on the HD-1910.
FAMILY = RL / "logs" / "rsl_rl" / "flamingocyclehard_flat_hd1910"

#: The first run of v2. Only runs at or after this one are searched for a
#: checkpoint: v1's run (`2026-12-08_00-52-11_...`) has a model_2800.pt of
#: its own, and measuring that would be measuring the wrong policy --
#: silently, because the file name and the size are exactly what a v2
#: checkpoint looks like.
V2_FLOOR = "2026-12-08_10-29-15"


def find_checkpoint(run_dir: Path, iteration: int) -> Path | None:
    """The checkpoint of an iteration, wherever it lives.

    A run that is resumed writes into a NEW directory: the 13:08 restart of
    the 10:29 run put model_1900 and everything after it into
    `2026-12-08_13-08-47_...`, so model_1800 is in the OLD directory and
    model_2800 in the new one. The policy at an iteration does not depend on
    which directory holds it, so when the run directory does not have the
    checkpoint, the family is searched.

    Only runs at or after V2_FLOOR are searched -- see the note there.
    """
    direct = run_dir / f"model_{iteration}.pt"
    if direct.is_file():
        return direct
    if not FAMILY.is_dir():
        return None
    runs = [d for d in FAMILY.iterdir() if d.is_dir()]
    runs = [d for d in runs if "_".join(d.name.split("_")[:2]) >= V2_FLOOR]
    runs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    for other in runs:
        candidate = other / f"model_{iteration}.pt"
        if candidate.is_file():
            return candidate
    return None

HOLD_INSTRUMENT = ("脚本化命令（双脚着地起步，命令点名站哪一侧）+ 接触传感器 + "
                   "相对另一只脚的离地高度")


def _run(cmd: list[str], timeout: float) -> int:
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
    try:
        done = subprocess.run([str(c) for c in cmd], cwd=str(DUCK), capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return 124
    if done.returncode != 0:
        for line in ((done.stdout or "") + (done.stderr or "")).splitlines()[-6:]:
            print("   " + line, flush=True)
    return done.returncode


def hold(tag: str, iteration: int, run_dir: Path) -> dict | None:
    """The hold measurement of one checkpoint, measured once and kept."""
    HOLD_DIR.mkdir(parents=True, exist_ok=True)
    path = HOLD_DIR / f"{tag}-it{iteration}.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    ckpt = find_checkpoint(run_dir, iteration)
    if ckpt is None:
        return None
    code = _run([str(RL_PY), str(RUNS / "measure_hold_stances.py"),
                 "--checkpoint", str(ckpt), "--label", f"{tag}-it{iteration}",
                 "--json", str(path)], 2400)
    if code != 0 or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def hold_points(tag: str) -> list[dict]:
    """Every hold measurement of a run, in iteration order."""
    out: list[dict] = []
    for path in sorted(HOLD_DIR.glob(f"{tag}-it*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        sides = data.get("sides") or {}
        values = [row.get("mean_swing_clearance_mm") for row in sides.values()
                  if isinstance(row.get("mean_swing_clearance_mm"), (int, float))]
        if not values:
            continue
        iteration = int(path.stem.split("it")[-1])
        out.append({
            "iteration": iteration,
            "best_mm": round(max(values), 1),
            "weak_mm": round(min(values), 1),
            "sides": sides,
        })
    return sorted(out, key=lambda row: row["iteration"])


def long_sample(tag: str) -> dict:
    """The long-sample measurements of a run, by iteration."""
    path = DUCK / "share" / f"flamingo_{tag}_trajectory_verdict.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def fall_rate(tag: str, iteration: int) -> float | None:
    """The fall rate of one checkpoint, from the long sample."""
    record = long_sample(tag).get(str(iteration)) or {}
    value = record.get("fall_rate_per_1000_steps")
    return float(value) if isinstance(value, (int, float)) else None


def single_support(tag: str, iteration: int) -> float | None:
    """How often the duck held single support over the long sample."""
    record = long_sample(tag).get(str(iteration)) or {}
    value = record.get("correct_single_support_pct")
    return float(value) if isinstance(value, (int, float)) else None


if __name__ == "__main__":
    # A quick look at what is measured so far.
    for tag in sys.argv[1:] or ["v1", "v2"]:
        print(f"=== {tag}")
        for row in hold_points(tag):
            sides = row["sides"]
            for name, data in sorted(sides.items()):
                print(f"  it {row['iteration']:>5} {name:<13} "
                      f"{data.get('mean_swing_clearance_mm'):>7} mm  "
                      f"stance down {data.get('stance_down_frac')}  "
                      f"swing down {data.get('swing_down_frac')}")
