#!/usr/bin/env python3
"""Measure the two stances of a flamingo policy, from the pose the robot starts in.

**Why a second instrument.** The long sampled run (`measure_flamingo.py`) lets
the TASK draw the command: the side is drawn at reset and zeroed half the time
("the runtime's idle command"). A frame whose side is zero cannot be counted
against a side -- the policy was never told which foot to lift -- and putting
those frames into a side's average makes a stance look broken that is not.
That is exactly what happened to v1's left stance: it read 5 mm while the
scripted command showed the same checkpoint standing on that side with the
swing foot 173 mm in the air.

So the stance numbers come from the SCRIPTED command: the duck spawns on both
feet (what the robot is like when the daemon writes the posture flag), and the
command names one side, holds it, comes back to two feet, then names the other
side. That is the scenario the complaint is about, and it has no ambiguous
frames: every frame belongs to a named side.

For each side it reports:

    stance_down_frac      how often the STANDING foot is on the floor. A duck
                          that hops with both feet in the air fails this, so a
                          high swing height cannot be bought by jumping.
    swing_clearance_mm    how far the swing foot is above the standing one --
                          measured against the other foot, so the duck's own
                          bounce cancels out.
    swing_down_frac       how often the SWING foot is still on the floor.

    python measure_hold_stances.py --checkpoint <model_800.pt> --json out.json
    python measure_hold_stances.py --onnx <policy.onnx> --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DUCK = Path("D:/duck")
RL = DUCK / "repos" / "microduck_rl"
PYTHON = RL / ".venv" / "Scripts" / "python.exe"
SCRIPT = DUCK / "runs" / "script_flamingo_command.py"
SCRIPT_JSON = DUCK / "runs" / "script_right_stand_left_stand.json"
ONNXDIR = DUCK / "logs" / "night" / "onnx" / "traj"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"

#: Only the settled part of a stance counts: the lift is scheduled over the
#: first second (alpha), and a frame in the middle of the lift is a frame
#: where the foot is on its way up, not a stance.
ALPHA_MIN = 0.6

LINE = re.compile(
    r"^\s*(\d+)\s+([\d.]+)\s+\[([-+]?[\d.]+),([-+]?[\d.]+)\]\s+([-+]?[\d.]+)\s+"
    r"([-+]?[\d.]+)\s+(\d)/(\d)\s+([-+]?[\d.]+)\s*/\s*([-+]?[\d.]+)\s*$")


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def export_onnx(checkpoint: Path, out: Path) -> bool:
    """Export on the CPU: the GPU is carrying the training run."""
    if out.is_file() and out.stat().st_size > 0:
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
    code = subprocess.run(
        [str(PYTHON), "scripts/export.py", TASK, "--checkpoint-file", str(checkpoint),
         "--onnx-file", str(out), "--num-envs", "1", "--device", "cpu"],
        cwd=str(RL), capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=1800, env=env)
    if code.returncode != 0:
        print("export failed:", (code.stdout + code.stderr)[-800:])
    return code.returncode == 0 and out.is_file()


def run_scripted(onnx: Path) -> list[dict]:
    code = subprocess.run(
        [str(PYTHON), str(SCRIPT), "--task", TASK, "--onnx", str(onnx),
         "--script-file", str(SCRIPT_JSON), "--spawn-standing", "--every", "5"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=2400)
    if code.returncode != 0:
        print("scripted command failed:", (code.stdout + code.stderr)[-800:])
        return []
    frames = []
    for line in code.stdout.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        frames.append({
            "step": int(m.group(1)), "t": float(m.group(2)),
            "flag": float(m.group(3)), "side": float(m.group(4)),
            "alpha": float(m.group(5)), "roll": float(m.group(6)),
            "left_down": int(m.group(7)), "right_down": int(m.group(8)),
            "left_mm": float(m.group(9)), "right_mm": float(m.group(10)),
        })
    return frames


def measure(frames: list[dict]) -> dict:
    """Per side: how the stance is actually held."""
    out: dict = {}
    for side, swing_is_left in ((1.0, True), (-1.0, False)):
        rows = [f for f in frames
                if f["flag"] > 0.5 and abs(f["side"] - side) < 0.5 and f["alpha"] >= ALPHA_MIN]
        name = "right_stance" if side > 0 else "left_stance"
        if not rows:
            out[name] = {"frames": 0}
            continue
        swing_down = [f["left_down"] if swing_is_left else f["right_down"] for f in rows]
        stance_down = [f["right_down"] if swing_is_left else f["left_down"] for f in rows]
        clearances = []
        for f in rows:
            swing = f["left_mm"] if swing_is_left else f["right_mm"]
            stance = f["right_mm"] if swing_is_left else f["left_mm"]
            clearances.append(swing - stance)
        out[name] = {
            "frames": len(rows),
            "swing_foot": "left" if swing_is_left else "right",
            "stance_foot": "right" if swing_is_left else "left",
            "mean_swing_clearance_mm": round(sum(clearances) / len(clearances), 1),
            "max_swing_clearance_mm": round(max(clearances), 1),
            "min_swing_clearance_mm": round(min(clearances), 1),
            "swing_down_frac": round(sum(swing_down) / len(swing_down), 3),
            "stance_down_frac": round(sum(stance_down) / len(stance_down), 3),
            "mean_roll_deg": round(sum(f["roll"] for f in rows) / len(rows), 1),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--label", default=None)
    args = ap.parse_args(argv)

    onnx = args.onnx
    if onnx is None:
        if not args.checkpoint:
            print("give --checkpoint or --onnx")
            return 2
        iteration = args.checkpoint.stem.split("_")[-1]
        # The ONNX cache is named after the RUN, not after the iteration alone:
        # v1 and v2 both have a model_4499.pt, and the file name has to tell
        # them apart. It used to be "<grandparent dir>-it<N>.onnx", which is the
        # same string for every run of this family -- so the first run measured
        # won the name and the next one silently measured THAT policy (v2's
        # it4499 hold came out with v1's numbers, 159.2 / 10.2 mm).
        onnx = ONNXDIR / f"{args.checkpoint.parent.name}-it{iteration}.onnx"
        if not export_onnx(args.checkpoint, onnx):
            return 4
    elif not onnx.is_file():
        print(f"{onnx} does not exist")
        return 2

    frames = run_scripted(onnx)
    if not frames:
        print("no frames parsed from the scripted command")
        return 5

    sides = measure(frames)
    best = max((v.get("mean_swing_clearance_mm", 0.0) for v in sides.values()
                if v.get("frames")), default=0.0)
    worst = min((v.get("mean_swing_clearance_mm", 0.0) for v in sides.values()
                 if v.get("frames")), default=0.0)
    out = {
        "label": args.label or onnx.stem,
        "task": TASK,
        "onnx": str(onnx),
        "instrument": "脚本化命令（双脚着地起步，命令点名要站哪一侧）+ 接触传感器 + 相对离地高度",
        "sides": sides,
        "best_mean_clearance_mm": best,
        "worst_mean_clearance_mm": worst,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
