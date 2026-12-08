#!/usr/bin/env python3
"""The full flamingo verdict for one policy: scripted command + long sample.

Two experiments, because each one alone can mislead:

* **the scripted command** (`D:\\duck\\runs\\script_flamingo_command.py`) writes
  the twist buffer directly, so the policy is asked for a side it is not
  already standing in. This is the only test that shows whether it follows
  the command at all.
* **the long sample** (`measure_flamingo.py`) counts how often the swing foot
  actually LEFT THE GROUND. The published XL330 policy passes "correct single
  support" most of the time while leaning the trunk 25 degrees with both feet
  planted — a fake stand. That is what this catches.

    python final_flamingo_verdict.py --onnx <policy.onnx> --task <task>
    python final_flamingo_verdict.py --onnx <policy.onnx> --seconds 120

Runs on the CPU. Everything it does is read-only apart from the JSON it
writes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DUCK = Path("D:/duck")
PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
SCRIPT = DUCK / "runs" / "script_flamingo_command.py"
SCRIPT_JSON = DUCK / "runs" / "script_right_stand_left_stand.json"
MEASURE = DUCK / "share" / "tools" / "measure_flamingo.py"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--label", default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    label = args.label or Path(args.onnx).stem
    out: dict = {"label": label, "task": args.task, "onnx": args.onnx}

    print("=== 1/2 脚本化命令（右脚站 → 落回 → 左脚站 → 落回）===", flush=True)
    proc = subprocess.run(
        [str(PYTHON), str(SCRIPT), "--task", args.task, "--onnx", args.onnx,
         "--script-file", str(SCRIPT_JSON), "--spawn-standing", "--every", "25"],
        cwd=str(DUCK / "repos" / "microduck_rl"),
        capture_output=True, text=True, timeout=2400,
    )
    lines = [l for l in (proc.stdout or "").splitlines()
             if l.strip() and l.strip()[0].isdigit()]
    out["scripted_command_log"] = lines
    for line in lines:
        print("   " + line)

    print("\n=== 2/2 长采样统计 ===", flush=True)
    proc2 = subprocess.run(
        [str(PYTHON), str(MEASURE), "--task", args.task, "--onnx", args.onnx,
         "--seconds", str(args.seconds), "--label", label],
        cwd=str(DUCK / "repos" / "microduck_rl"),
        capture_output=True, text=True, timeout=7200,
    )
    if proc2.returncode != 0:
        print((proc2.stderr or "")[-800:], file=sys.stderr)
        return proc2.returncode
    stats = json.loads(proc2.stdout[proc2.stdout.index("{"):proc2.stdout.rindex("}") + 1])
    out["stats"] = stats

    # The verdict, in one place.
    swing = stats.get("swing_foot_detail") or {}
    never = stats.get("one_foot_frames_swing_never_left_ground_pct")
    checks = {
        "correct_single_support > 90%":
            (stats.get("correct_single_support_pct") or 0) > 90,
        "both_down_while_asked < 10%":
            (stats.get("both_down_while_asked_pct") or 100) < 10,
        "swing foot never left ground < 20%":
            never is not None and never < 20,
        "mean swing clearance > 100 mm":
            all(v.get("mean_swing_clearance_mm", 0) > 100 for v in swing.values())
            if swing else False,
        "fall rate <= 1.5 per 1000 steps":
            (stats.get("fall_rate_per_1000_steps") or 99) <= 1.5,
    }
    out["checks"] = checks
    out["passed"] = all(checks.values())

    print("\n=== 判据 ===")
    for name, ok in checks.items():
        print(f"   [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\n结论: {'全部通过' if out['passed'] else '有未通过项'}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
