#!/usr/bin/env python3
"""Forget a job in the night queue's state file, so the next night runs it again.

The queue skips a job whose state record says `done`:

    pending = [job for job in queue["jobs"] if state["jobs"].get(task, {}).get("status") != "done"]

So once a family has been trained, it stays "done" for good — which is right
for "carry on with what is left", and wrong for "train this one again with a
different reward".  A retrain needs its record dropped: the queue then sees no
record, runs the job from scratch, and the ONNX it exports is the new one.

    python reset_queue_state.py Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910
    python reset_queue_state.py --list
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

STATE = Path("D:/duck/share/night_state_hd1910.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tasks", nargs="*", help="task ids to forget")
    ap.add_argument("--list", action="store_true", help="show the state file and stop")
    ap.add_argument("--state", type=Path, default=STATE)
    args = ap.parse_args()

    state = json.loads(args.state.read_text(encoding="utf-8"))
    jobs = state.get("jobs", {})

    if args.list or not args.tasks:
        print(f"{len(jobs)} jobs in {args.state}:\n")
        for task, rec in sorted(jobs.items(), key=lambda kv: str(kv[1].get("order", 0))):
            print(f"  {str(rec.get('order', '?')):>3} {task:<56} {rec.get('status')}")
        return 0

    unknown = [t for t in args.tasks if t not in jobs]
    for task in args.tasks:
        if task in jobs:
            rec = jobs.pop(task)
            print(f"forgot {task} (was {rec.get('status')})")
    if unknown:
        print(f"not in the state file: {unknown}")

    tmp = args.state.with_suffix(args.state.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(args.state)
    print(f"\nwritten: {args.state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
