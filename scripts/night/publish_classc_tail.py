#!/usr/bin/env python3
"""Publish the class-C HD-1910 families the queue is still training.

Same shape as `publish_remaining_hd1910.py`, but the families come from the
command line: these are the ones the night queue starts after the first batch,
so their job ids are only known at run time.

    python publish_classc_tail.py Mjlab-Expressive-Hmph-R2-MicroDuck-HD1910 \
                                 Mjlab-Expressive-Cmu05T05DanceHighKick-MicroDuck-HD1910

Every family listed here is a class-C (phase-driven) one, so the publisher
renders its own canonical preview -- nothing has to be rendered beforehand.

A family the queue did not finish before the deadline is left alone: the
waiter stops at `--deadline` (default 09:40, ten minutes after the queue's own
09:00 gate) and says so in the results file.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DUCK = Path("D:/duck")
SIMPY = DUCK / "repos" / "microduck-sim" / ".venv" / "Scripts" / "python.exe"
STATE = DUCK / "share" / "night_state_hd1910.json"
PLAN = DUCK / "share" / "night_publish_plan.json"
RESULTS = DUCK / "runs" / "publish_classc_tail.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], timeout: float) -> int:
    log("run: " + " ".join(str(c) for c in cmd))
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""  # the queue owns the VRAM
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(cmd, cwd=str(DUCK), timeout=timeout, env=env,
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT after {timeout}s")
        return 124
    for line in ((proc.stdout or "") + (proc.stderr or "")).splitlines()[-12:]:
        log("   | " + line)
    return proc.returncode


def state_status(task_id: str) -> str | None:
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return ((state.get("jobs") or {}).get(task_id) or {}).get("status")


def wait_for(task_id: str, deadline: float) -> bool:
    while time.time() < deadline:
        status = state_status(task_id)
        if status == "done":
            time.sleep(15)  # let the queue finish writing the export
            return True
        if status in ("failed_train", "failed_smoke", "failed_export"):
            log(f"{task_id}: the queue recorded {status}")
            return False
        log(f"{task_id}: still {status or 'unknown'} "
            f"({int(deadline - time.time()) // 60} min left)")
        time.sleep(60)
    log(f"{task_id}: not finished before the deadline")
    return False


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: publish_classc_tail.py <task id> [...]", file=sys.stderr)
        return 2
    deadline_at = os.environ.get("DEADLINE_AT")
    if deadline_at:
        deadline = datetime.strptime(deadline_at, "%Y-%m-%d %H:%M").timestamp()
    else:
        deadline = time.time() + 2 * 3600

    results: list[dict] = []
    ready: list[str] = []
    for task_id in argv:
        if wait_for(task_id, deadline):
            ready.append(task_id)
        else:
            results.append({"task_id": task_id, "status": "not finished in time"})

    if not ready:
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
        log("nothing to publish")
        return 1

    code = run([str(SIMPY), str(DUCK / "share" / "tools" / "night_publish_plan.py"),
                "--json", str(PLAN)], timeout=900)
    log(f"plan rebuilt (exit {code})")

    for task_id in ready:
        # the publisher filters on the task id, so the family name is enough
        name = task_id.split("-MicroDuck")[0].removeprefix("Mjlab-")
        code = run([str(SIMPY), str(DUCK / "runs" / "publish_night_hd1910.py"),
                    "--only", name], timeout=3600)
        results.append({"task_id": task_id,
                        "status": "published" if code == 0 else f"publish exit {code}"})
        log(f"{task_id}: publish exit {code}")

    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
