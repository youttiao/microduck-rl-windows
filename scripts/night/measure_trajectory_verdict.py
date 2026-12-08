#!/usr/bin/env python3
"""Measure a training run's checkpoints with the PRIMARY instrument.

Why a second instrument: `flamingo_side_gate.py` reads the foot site's ABSOLUTE
height (site_xpos z). A duck that hops with BOTH feet in the air scores 160 mm
on that scale, so the gate cannot tell "standing on one foot" from "jumping".
The complaint this whole exercise answers ("both feet on the ground") is only
visible in the contact-based measurement:

  * `feet_ground_contact` says whether a foot is TOUCHING the floor;
  * the clearance is measured against the OTHER foot in the same step, so the
    duck's own bounce cancels out.

On the very same checkpoint (v1, iteration 800) the two instruments say
159.5 mm and 10.2 mm. The 10.2 mm is the truth: that duck was NOT standing on
one foot.

So the trajectory of a run is measured here with `final_flamingo_verdict.py`
(the scripted command + the long sampled run), and the numbers are comparable
point by point between runs -- which is what the stop decision needs.

    python measure_trajectory_verdict.py --run-dir <dir> --tag v1 \
        --iters 800,1800,2800,3600,4499 --seconds 120

Writes `D:\\duck\\share\\flamingo_<tag>_trajectory_verdict.json`:

    {"<iteration>": {"correct_single_support_pct": ..., "swing": {...}}, ...}
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DUCK = Path("D:/duck")
RL = DUCK / "repos" / "microduck_rl"
sys.path.insert(0, str(DUCK / "runs"))
from flamingo_measure import find_checkpoint  # noqa: E402  - the helper lives next to this script
PY = RL / ".venv" / "Scripts" / "python.exe"
VERDICT = DUCK / "share" / "tools" / "final_flamingo_verdict.py"
OUTDIR = DUCK / "logs" / "night" / "onnx" / "traj"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def export_onnx(checkpoint: Path, out: Path) -> bool:
    """Export on the CPU: the GPU is carrying the training run."""
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if out.is_file() and out.stat().st_size > 0:
        return True
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
    code = subprocess.run(
        [str(PY), "scripts/export.py", TASK, "--checkpoint-file", str(checkpoint),
         "--onnx-file", str(out), "--num-envs", "1", "--device", "cpu"],
        cwd=str(RL), capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=1800, env=env)
    if code.returncode != 0:
        stamp(f"export failed for {checkpoint.name}: "
              f"{(code.stdout + code.stderr)[-400:]}")
        return False
    return out.is_file()


def compact(verdict: dict) -> dict:
    """The numbers that matter, out of a verdict json."""
    stats = verdict.get("stats") or {}
    swing = stats.get("swing_foot_detail") or {}
    per_side = stats.get("per_side") or {}
    out = {
        "correct_single_support_pct": stats.get("correct_single_support_pct"),
        "both_down_while_asked_pct": stats.get("both_down_while_asked_pct"),
        "wrong_foot_down_pct": stats.get("wrong_foot_down_pct"),
        "fall_rate_per_1000_steps": stats.get("fall_rate_per_1000_steps"),
        "trunk_tilt_deg_mean": (stats.get("trunk_tilt_deg") or {}).get("mean"),
        "one_foot_frames_neither_down_pct": stats.get("one_foot_frames_neither_foot_down_pct"),
        "per_side": {
            name: {
                "correct_single_support_pct": row.get("correct_single_support_pct"),
                "mean_swing_clearance_mm": (swing.get(name) or {}).get("mean_swing_clearance_mm"),
                "max_swing_clearance_mm": (swing.get(name) or {}).get("max_swing_clearance_mm"),
                "never_left_ground_pct": (swing.get(name) or {}).get("swing_foot_never_left_ground_pct"),
            }
            for name, row in per_side.items()
        },
    }
    means = [v.get("mean_swing_clearance_mm") for v in out["per_side"].values()
             if v.get("mean_swing_clearance_mm") is not None]
    out["best_mean_mm"] = max(means) if means else None
    out["worst_mean_mm"] = min(means) if means else None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--iters", default="800,1800,2800,3600,4499")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    points = [int(x) for x in args.iters.split(",") if x.strip()]
    out_path = args.out or (DUCK / "share" / f"flamingo_{args.tag}_trajectory_verdict.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Keep what is already measured: the file is written after every point.
    data: dict = {}
    if out_path.is_file():
        try:
            data = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}

    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})

    for iters in points:
        if str(iters) in data:
            stamp(f"it {iters}: already measured")
            continue
        ckpt = find_checkpoint(args.run_dir, iters)
        if ckpt is None:
            stamp(f"it {iters}: no checkpoint yet")
            continue
        onnx = OUTDIR / f"{args.tag}-it{iters}.onnx"
        if not export_onnx(ckpt, onnx):
            continue
        stamp(f"it {iters}: measuring ({args.seconds:g} s of commands)")
        tmp = DUCK / "share" / f"_verdict_{args.tag}_it{iters}.json"
        code = subprocess.run(
            [str(PY), str(VERDICT), "--onnx", str(onnx), "--task", TASK,
             "--seconds", str(args.seconds), "--label", f"{args.tag}-it{iters}",
             "--json", str(tmp)],
            cwd=str(RL), capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=5400, env=env)
        if code.returncode != 0:
            stamp(f"it {iters}: the verdict failed ({code.returncode}): "
                  f"{(code.stderr or '')[-300:]}")
            continue
        try:
            verdict = json.loads(tmp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            stamp(f"it {iters}: could not read the verdict ({exc})")
            continue
        record = compact(verdict)
        record["iteration"] = iters
        record["checkpoint"] = str(ckpt)
        record["onnx"] = str(onnx)
        record["seconds"] = args.seconds
        data[str(iters)] = record
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        sides = record["per_side"]
        stamp(f"it {iters}: single support {record['correct_single_support_pct']}% · "
              f"both down {record['both_down_while_asked_pct']}% · "
              + " · ".join(f"{name} {row['mean_swing_clearance_mm']} mm"
                           for name, row in sides.items()))
        try:
            tmp.unlink()
        except OSError:
            pass

    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    stamp(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
