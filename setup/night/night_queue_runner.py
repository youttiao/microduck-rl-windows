"""Run tonight's training queue under a scheduled task, with a log we can tail.

Why a wrapper: `schtasks` is the only way to get the queue off this session's
process tree (a `run_in_background` shell is killed when the turn ends), and the
scheduled task's own console output goes nowhere. This wrapper runs the queue as
a child, appends its output to a log file, and appends a start/end marker so a
restart after a crash or a reboot is visible.

The queue itself takes the lock file (D:\\duck\\share\\night_queue.lock) and
refuses to start while another live run holds it, so the 30-minute repeat of the
scheduled task is a watchdog, not a second queue.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

PYTHON = r"D:\duck\repos\microduck_rl\.venv\Scripts\python.exe"
QUEUE = r"D:\duck\setup\night_queue.py"
QUEUE_JSON = r"D:\duck\share\night_queue_hd1910.json"
STATE = r"D:\duck\share\night_state_hd1910.json"
LOG = Path(r"D:\duck\logs\night\queue_hd1910.log")
DEADLINE = "09:00"
#: The evening window's deadline: the queue may start jobs until 23:55.
EVENING_DEADLINE = "23:55"
WORKERS = "2"

#: Which queue tonight is. The pointer file lets the night be switched by
#: writing one JSON file instead of editing this script and recreating the
#: scheduled task — and the state file stays the same across nights, so a job
#: that was interrupted can be continued by the next night's queue.
ACTIVE = Path(r"D:\duck\share\night_active_queue.json")


def active() -> dict:
    """The queue, state and log for the coming night."""
    cfg = {"queue": QUEUE_JSON, "state": STATE, "log": str(LOG)}
    try:
        raw = ACTIVE.read_text(encoding="utf-8-sig")
    except OSError:
        return cfg
    try:
        pointer = json.loads(raw)
    except ValueError as exc:
        # Loud, not silent: falling back to the default queue would run the
        # wrong night's jobs without anybody noticing.
        print(f"warning: {ACTIVE} is not valid JSON ({exc}) — using the default queue")
        return cfg
    for key in ("queue", "state", "log"):
        if pointer.get(key):
            cfg[key] = pointer[key]
    return cfg


def window_deadline(now: datetime) -> str | None:
    """The deadline the queue may use at this moment, or None if it must not start.

    * before 09:00: the night's deadline. The queue's own `--deadline 09:00`
      rolls over to tomorrow's 09:00 once 09:00 has passed, so a trigger at
      00:30 gets a full night;
    * 09:00-20:00: nothing. The day belongs to the owner;
    * 20:00-24:00: the evening window, with a 23:55 deadline, so the card does
      not sit idle between the hand-started queue's 20:00 deadline and midnight;
    * after midnight the first rule applies again.
    """
    deadline = now.replace(hour=9, minute=0, second=0, microsecond=0)
    if now < deadline:
        return DEADLINE
    evening_start = now.replace(hour=20, minute=0, second=0, microsecond=0)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    if evening_start <= now < midnight:
        return EVENING_DEADLINE
    return None


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)

    # Hard stop: the night ends at 09:00 Beijing. The scheduled task repeats every
    # 30 minutes (that repeat is the watchdog for a crash or a reboot), and the
    # queue's own `--deadline 09:00` rolls over to tomorrow once 09:00 has passed.
    # Without this guard a trigger at 23:45 would start a queue that runs all night.
    now = datetime.now()
    queue_deadline = window_deadline(now)

    # `--force` starts the queue even in the daytime window (09:00-20:00). It is
    # what a manual restart needs: the queue was killed in the middle of the
    # evening's jobs, and the work has to be picked up again right away rather
    # than at 20:00. The deadline is then given explicitly, so the queue still
    # stops starting new jobs at a known hour.
    forced_deadline = None
    if "--force" in sys.argv:
        queue_deadline = None
        forced_deadline = "20:00"
        for index, arg in enumerate(sys.argv):
            if arg == "--deadline" and index + 1 < len(sys.argv):
                forced_deadline = sys.argv[index + 1]

    if queue_deadline is None and forced_deadline is None:
        with LOG.open("a", encoding="utf-8", errors="replace") as handle:
            handle.write(f"\n==== {now.isoformat(timespec='seconds')}: past the 09:00 "
                         f"deadline, not starting ====\n")
            handle.flush()
        return 0
    if forced_deadline is not None:
        queue_deadline = forced_deadline

    cfg = active()
    argv = [
        PYTHON, QUEUE,
        "--queue", cfg["queue"],
        "--state", cfg["state"],
        "--deadline", queue_deadline,
        "--workers", WORKERS,
    ]
    if "--print-config" in sys.argv:
        print(" ".join(argv))
        print(f"log: {cfg['log']}")
        return 0
    with Path(cfg["log"]).open("a", encoding="utf-8", errors="replace") as handle:
        handle.write(f"\n==== queue start {datetime.now().isoformat(timespec='seconds')} "
                     f"(deadline {queue_deadline}) ====\n")
        handle.write(" ".join(argv) + "\n")
        handle.flush()
        proc = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT)
        handle.write(f"==== queue exit {proc.returncode} at "
                     f"{datetime.now().isoformat(timespec='seconds')} ====\n")
        handle.flush()
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
