#!/usr/bin/env python3
"""Was last night's queue efficient? Where did the GPU hours actually go?

Reads the queue's own records (`night_state.json`), the plan (`night_queue.json`), the registry
dump (`registry_dump.json`) and the log mtimes, and prints:

* how much of the window the GPU was actually busy (worker-minutes vs wall clock x workers),
* what each finished policy cost per 1000 iterations,
* how far each policy is below the registry's own `max_iterations` (the under-training ratio),
* what was wasted (failed runs, runs killed mid-flight) and what is still recoverable.

    python night_efficiency.py [--deadline 09:00]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

DUCK = Path("D:/duck")
STATE = DUCK / "share" / "night_state.json"
QUEUE = DUCK / "share" / "night_queue.json"
REGISTRY = DUCK / "share" / "registry_dump.json"
LOGDIR = DUCK / "logs" / "night"


def parse_ts(text: str) -> datetime:
    return datetime.fromisoformat(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deadline", default="09:00", help="the window's end, HH:MM")
    args = ap.parse_args(argv)

    state = json.loads(STATE.read_text(encoding="utf-8"))["jobs"]
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))["jobs"]
    registry = {r["task_id"]: r for r in json.loads(REGISTRY.read_text(encoding="utf-8"))}

    starts = [parse_ts(r["started"]) for r in state.values() if r.get("started")]
    first_start = min(starts)
    last_log = max((p.stat().st_mtime for p in LOGDIR.glob("*.log")), default=0)
    last_activity = datetime.fromtimestamp(last_log) if last_log else max(starts)
    deadline = datetime.combine(first_start.date() + timedelta(days=1),
                                datetime.strptime(args.deadline, "%H:%M").time())
    if deadline <= first_start:
        deadline += timedelta(days=1)

    workers = 2
    window_min = (deadline - first_start).total_seconds() / 60.0
    busy_min = sum(sum(r.get("minutes", {}).values()) for r in state.values())

    # The two runs killed by the 08:02 abort never wrote their train minutes: the state record
    # only has the smoke step, and Sassy-R2 lost its record entirely. Recover the real cost from
    # the log mtimes.
    # A run that finished or failed has its minutes in the ledger; only a run that was still
    # training when the process died is missing them. Sassy-R2 lost its whole state record.
    unrecorded = []
    for log in sorted(LOGDIR.glob("*.log")):
        if log.name.endswith((".smoke.log", ".export.log")):
            continue
        parts = log.name.removesuffix(".log").split("_", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            continue
        task_id = parts[2]
        rec = state.get(task_id) or {}
        status = str(rec.get("status") or "")
        if status == "done" or status.startswith("failed"):
            continue
        smoke_log = log.with_suffix(".smoke.log")
        train_start = (datetime.fromtimestamp(smoke_log.stat().st_mtime) if smoke_log.is_file()
                       else datetime.fromtimestamp(log.stat().st_ctime))
        end = datetime.fromtimestamp(log.stat().st_mtime)
        if end > train_start:
            unrecorded.append((task_id, (end - train_start).total_seconds() / 60.0))

    unrecorded_min = sum(m for _, m in unrecorded)
    total_busy = busy_min + unrecorded_min
    capacity = window_min * workers

    print("=== window ===")
    print(f"queue started      {first_start:%Y-%m-%d %H:%M:%S}")
    print(f"last GPU activity  {last_activity:%Y-%m-%d %H:%M:%S}")
    print(f"deadline           {deadline:%Y-%m-%d %H:%M}")
    print(f"window             {window_min:.1f} min x {workers} workers = {capacity:.1f} worker-min")
    print()
    print("=== how busy was the GPU ===")
    print(f"recorded in state      {busy_min:8.1f} worker-min ({busy_min / 60:.2f} h)")
    print(f"killed runs, unlogged  {unrecorded_min:8.1f} worker-min ({unrecorded_min / 60:.2f} h)")
    for task_id, minutes in unrecorded:
        print(f"    {task_id}: {minutes:.1f} min of training that never reached the ledger")
    print(f"total busy             {total_busy:8.1f} worker-min ({total_busy / 60:.2f} h)")
    print(f"utilisation            {100 * total_busy / capacity:5.1f}% of the window")
    idle = window_min - last_activity.timestamp() and (
        (deadline - last_activity).total_seconds() / 60.0)
    print(f"idle after last activity {idle:.1f} min ({100 * idle / window_min:.1f}% of the window)")
    print()

    print("=== what each finished policy cost ===")
    print(f"{'task':<52} {'iters':>6} {'train min':>9} {'min/1000':>8} {'registry':>9} {'ratio':>6}")
    ratios = []
    for task_id, rec in sorted(state.items(), key=lambda kv: kv[1].get("order", 0)):
        if rec.get("status") != "done":
            continue
        iters = rec.get("iters") or 0
        train = rec.get("minutes", {}).get("train", 0.0)
        reg = (registry.get(task_id) or {}).get("max_iterations")
        ratio = (reg / iters) if (reg and iters) else None
        if ratio:
            ratios.append(ratio)
        print(f"{task_id:<52} {iters:>6} {train:>9.1f} "
              f"{(train / iters * 1000) if iters else 0:>8.1f} {reg if reg else '-':>9} "
              f"{f'{ratio:.1f}x' if ratio else '-':>6}")
    if ratios:
        print(f"\nunder-training vs the registry's own max_iterations: "
              f"min {min(ratios):.1f}x, max {max(ratios):.1f}x, mean {sum(ratios) / len(ratios):.1f}x")
    print()

    print("=== waste ===")
    for task_id, rec in sorted(state.items(), key=lambda kv: kv[1].get("order", 0)):
        if str(rec.get("status", "")).startswith("failed"):
            spent = sum(rec.get("minutes", {}).values())
            print(f"failed  {task_id}: {spent:.2f} min ({rec.get('error')})")
    print(f"killed  {unrecorded_min:.1f} worker-min on runs that produced no policy "
          f"(checkpoints survive, so most of it is recoverable)")
    print()

    print("=== plan vs what happened ===")
    planned = len(queue)
    done = sum(1 for r in state.values() if r.get("status") == "done")
    print(f"planned {planned} · done {done} · failed {sum(1 for r in state.values() if str(r.get('status', '')).startswith('failed'))}"
          f" · killed {len(unrecorded)} · never started {planned - len(state) - len(unrecorded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
