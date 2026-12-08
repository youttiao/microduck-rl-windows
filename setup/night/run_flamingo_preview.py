"""Keep the site's "训练中" panel up to date, from a scheduled task.

Same reason as `run_flamingo_v2_finish.py`: a shell started in this session
dies with the turn, so the panel would freeze at whatever it last published.

It runs one round of `runs/dev_preview_publish.py --once`: find the newest
checkpoint, measure it, render the two-stance clip, write `status.json` and
upload it to the preview repository. The round is idempotent -- an iteration
that is already published is skipped -- so the 30-minute repeat is a watchdog
rather than a second publisher.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PYTHON = r"D:\duck\repos\microduck_rl\.venv\Scripts\python.exe"
PUBLISHER = r"D:\duck\runs\dev_preview_publish.py"
LOG = Path(r"D:\duck\logs\night\dev_preview_loop.log")
LOCK = Path(r"D:\duck\share\dev_preview.lock")
LATEST_START_HOUR = 23


def alive(pid: int) -> bool:
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return str(pid) in (result.stdout or "")


def locked() -> bool:
    try:
        pid = int(LOCK.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    return pid > 0 and alive(pid)


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    if now.hour >= LATEST_START_HOUR:
        return 0
    if locked():
        with LOG.open("a", encoding="utf-8", errors="replace") as handle:
            handle.write(f"\n==== {now.isoformat(timespec='seconds')}: a round is "
                         f"already running, skipping ====\n")
        return 0

    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    argv = [PYTHON, PUBLISHER, "--once"]
    with LOG.open("a", encoding="utf-8", errors="replace") as handle:
        handle.write(f"\n==== preview round {now.isoformat(timespec='seconds')} "
                     f"(pid {os.getpid()}) ====\n")
        handle.flush()
        try:
            proc = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT)
        finally:
            handle.write(f"==== preview round exit at "
                         f"{datetime.now().isoformat(timespec='seconds')} ====\n")
            handle.flush()
            try:
                LOCK.unlink()
            except OSError:
                pass
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
