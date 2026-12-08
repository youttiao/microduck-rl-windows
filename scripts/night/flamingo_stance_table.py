#!/usr/bin/env python3
"""The flamingo table that answers the user's question, in one run.

For one policy: command ONE stance at a time, from the standing pose, and
report what the duck actually did — the trunk roll, which foot is on the floor,
and how high the swing foot got.

    python flamingo_stance_table.py --onnx <policy.onnx> --task <task> [--seconds 8]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

DUCK = Path("D:/duck")
PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
SCRIPT = DUCK / "runs" / "script_flamingo_command.py"

STANCES = {
    "right_stance (side=+1, the LEFT foot swings)": DUCK / "runs" / "script_right_only.json",
    "left_stance  (side=-1, the RIGHT foot swings)": DUCK / "runs" / "script_left_only.json",
}

ROW = re.compile(r"^\s*(\d+)\s+([\d.]+)\s+\[([\d.]+),([+\-\d.]+)\]\s+([\d.]+)\s+([-\d.]+)\s+"
                  r"(\d)/(\d)\s+([-\d.]+)\s*/\s*([-\d.]+)\s*$")


def run_stance(onnx: str, task: str, script: Path, seconds: float) -> dict:
    proc = subprocess.run(
        [str(PYTHON), str(SCRIPT), "--task", task, "--onnx", onnx,
         "--script-file", str(script), "--spawn-standing", "--every", "50"],
        cwd=str(DUCK / "repos" / "microduck_rl"),
        capture_output=True, text=True, timeout=1800,
    )
    rows = []
    for line in (proc.stdout or "").splitlines():
        m = ROW.match(line)
        if not m:
            continue
        step, t, flag, side, alpha, roll, l_down, r_down, l_z, r_z = m.groups()
        rows.append({
            "t": float(t), "roll": float(roll), "alpha": float(alpha),
            "left_down": int(l_down), "right_down": int(r_down),
            "left_z_mm": float(l_z), "right_z_mm": float(r_z),
        })
    if not rows:
        raise SystemExit(f"no rows parsed from the scripted run:\n{(proc.stdout or '')[-800:]}\n"
                         f"{(proc.stderr or '')[-800:]}")
    # The settled part of the run: the last two thirds, after the ramp.
    tail = rows[int(len(rows) / 3):]
    # The trunk rolls TOWARD the stance foot: a positive roll means the right
    # foot is the stance one and the LEFT foot is the swing foot.
    swing = "left" if tail[0]["roll"] > 0 else "right"
    stance = "right" if swing == "left" else "left"
    heights = [r[f"{swing}_z_mm"] for r in tail]
    stance_z = [r[f"{stance}_z_mm"] for r in tail]
    return {
        "stance": f"{stance} foot down",
        "swing_foot": swing,
        "trunk_roll_deg": round(sum(r["roll"] for r in tail) / len(tail), 1),
        "swing_foot_height_mm": round(sum(heights) / len(heights), 1),
        "swing_foot_max_mm": round(max(heights), 1),
        "stance_foot_height_mm": round(sum(stance_z) / len(stance_z), 1),
        "swing_off_ground_pct": round(
            100.0 * sum(1 for r in tail
                        if (r["left_down"] == 0 if swing == "left" else r["right_down"] == 0))
            / len(tail), 1),
        "rows": len(tail),
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    ap.add_argument("--label", default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    out = {"label": args.label or Path(args.onnx).stem, "onnx": args.onnx, "task": args.task}
    print(f"== {out['label']} ==")
    for name, script in STANCES.items():
        row = run_stance(args.onnx, args.task, script, 8.0)
        out[name] = row
        print(f"  {name}")
        print(f"    stance foot down : {row['stance']}  (trunk roll {row['trunk_roll_deg']:+.1f}°)")
        print(f"    swing foot height: {row['swing_foot_height_mm']:.1f} mm "
              f"(max {row['swing_foot_max_mm']:.1f} mm), "
              f"off the ground in {row['swing_off_ground_pct']:.1f}% of the frames")
    if args.json:
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
