"""Run the flamingo v2 finish pipeline under a scheduled task.

Why a wrapper: a `run_in_background` shell lives in this session's process
tree and is killed when the turn ends -- that is exactly how the night queue
died at 13:00 and took the training with it. `schtasks` is the only thing that
survives the turn, so the publish path has to live there.

What it runs: `runs/finish_flamingo_v2.py --publish`, which waits for the run's
last checkpoint, measures it2800 / it3600 / it4499 with the hold instrument and
the long sample, puts them through the publish gate and the v1 comparison, and
publishes the best one to `youttiao/microduck-flamingo-cycle-hd1910-v2`.

The pipeline itself is safe to run twice (the measurements are cached and the
publisher skips a repository that already exists), but two runs at once would
measure the same checkpoint twice, so a lock file keeps them apart.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PYTHON = r"D:\duck\repos\microduck_rl\.venv\Scripts\python.exe"
PIPELINE = r"D:\duck\runs\finish_flamingo_v2.py"
LOG = Path(r"D:\duck\logs\night\finish_flamingo_v2.log")
LOCK = Path(r"D:\duck\share\flamingo_v2_finish.lock")
#: The pipeline waits this long for the training to finish before giving up.
PIPELINE_TIMEOUT_S = "25200"
#: After this hour the pipeline is not started any more: the day belongs to the
#: owner, and a publish that happens at 03:00 is not what anybody asked for.
LATEST_START_HOUR = 19


def alive(pid: int) -> bool:
    """Whether that process is still running.

    `os.kill(pid, 0)` is not the way to ask on Windows -- every signal value
    other than the console ones goes straight to TerminateProcess, so that
    "harmless" probe would kill the very process it is checking.
    """
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return str(pid) in (result.stdout or "")


def locked() -> bool:
    """Whether another run of the pipeline is alive."""
    try:
        pid = int(LOCK.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    if pid <= 0:
        return False
    return alive(pid)


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    if now.hour >= LATEST_START_HOUR:
        with LOG.open("a", encoding="utf-8", errors="replace") as handle:
            handle.write(f"\n==== {now.isoformat(timespec='seconds')}: past "
                         f"{LATEST_START_HOUR}:00, not starting ====\n")
        return 0
    if locked():
        with LOG.open("a", encoding="utf-8", errors="replace") as handle:
            handle.write(f"\n==== {now.isoformat(timespec='seconds')}: a pipeline "
                         f"is already running, skipping ====\n")
        return 0

    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    argv = [PYTHON, PIPELINE, "--publish", "--timeout", PIPELINE_TIMEOUT_S]
    with LOG.open("a", encoding="utf-8", errors="replace") as handle:
        handle.write(f"\n==== pipeline start {now.isoformat(timespec='seconds')} "
                     f"(pid {os.getpid()}) ====\n")
        handle.write(" ".join(argv) + "\n")
        handle.flush()
        try:
            proc = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT)
        finally:
            handle.write(f"==== pipeline exit at "
                         f"{datetime.now().isoformat(timespec='seconds')} ====\n")
            handle.flush()
            try:
                LOCK.unlink()
            except OSError:
                pass
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
