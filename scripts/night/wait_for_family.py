#!/usr/bin/env python3
"""Wait for the queue to export a family's ONNX, then rebuild the publish plan.

The queue writes the exported ONNX to `logs/night/onnx/<task id>.onnx` only
after the training has run to its last iteration, so the file's arrival is the
signal that the family is ready to publish. This waits for it, regenerates
`night_publish_plan.json` from what is on disk (the plan is the source of
truth for repo names, policy names and install classes), and prints the
plan's row for the family.

    python wait_for_family.py --task Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910 --timeout 2400
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

DUCK = Path("D:/duck")
ONNXDIR = DUCK / "logs" / "night" / "onnx"
PLAN = DUCK / "share" / "night_publish_plan.json"
PLAN_TOOL = DUCK / "share" / "tools" / "night_publish_plan.py"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--timeout", type=float, default=2400.0)
    ap.add_argument("--no-plan", action="store_true", help="do not rebuild the plan")
    args = ap.parse_args(argv)

    onnx = ONNXDIR / f"{args.task}.onnx"
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        if onnx.is_file() and onnx.stat().st_size > 0:
            age = time.time() - onnx.stat().st_mtime
            if age > 20:  # the export writes it in place; let it settle
                print(f"ONNX ready: {onnx} ({onnx.stat().st_size} bytes, age {age:.0f}s)")
                break
        time.sleep(20)
    else:
        print(f"timed out after {args.timeout:.0f}s waiting for {onnx}")
        return 1

    if not args.no_plan:
        done = subprocess.run([sys.executable, str(PLAN_TOOL), "--json", str(PLAN)],
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        print(done.stdout[-3000:])
        if done.stderr:
            print(done.stderr[-1000:], file=sys.stderr)

    rows = json.loads(PLAN.read_text(encoding="utf-8"))
    for row in rows:
        if row["task_id"] == args.task:
            print("\n=== the plan row ===")
            print(json.dumps(row, ensure_ascii=False, indent=2))
            return 0
    print(f"the plan has no row for {args.task}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
