"""Run the flamingo verdict as soon as tonight's ONNX exists.

The queue exports the flamingo policy when the training finishes (~05:50).
Nobody is guaranteed to be awake at that moment, so this runs from a scheduled
task: every 30 minutes it looks for the ONNX, and the first time it finds one
it runs the verdict and writes the JSON the closing report reads.

    python D:\\duck\\setup\\run_flamingo_verdict.py

It does nothing if the verdict JSON already exists, and it waits for the ONNX
to settle before trusting it (the export writes the file in place, and takes
about 15 seconds).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

DUCK = Path("D:/duck")
PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
VERDICT = DUCK / "share" / "tools" / "final_flamingo_verdict.py"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"
ONNX = DUCK / "logs" / "night" / "onnx" / f"{TASK}.onnx"
OUT = DUCK / "share" / "flamingo_verdict_hd1910_final.json"
LOG = DUCK / "logs" / "night" / "flamingo_verdict.log"
LOCK = DUCK / "share" / "flamingo_verdict.lock"

#: The export writes the file in place; wait until it has stopped changing.
ONNX_SETTLE_S = 90.0
#: How long the ONNX may be in the future before it is considered bogus.
CLOCK_SKEW_S = 300.0


def acquire_lock() -> bool:
    """One verdict at a time; the scheduled task repeats every 30 minutes."""
    try:
        if LOCK.exists():
            pid = int(LOCK.read_text(encoding="utf-8").split()[0])
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, timeout=30).stdout
            if str(pid) in out:
                print(f"a verdict is already running (pid {pid}) — nothing to do")
                return False
        LOCK.write_text(f"{os.getpid()}\n", encoding="utf-8")
        return True
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return True


def verdict_is_current() -> bool:
    """True when the stored verdict was measured on the ONNX that is on disk now.

    The ONNX path is per task, so a re-train (flamingo v2) overwrites it in
    place. Comparing the two mtimes is what makes the verdict follow the
    policy instead of being frozen at the first run of the night.
    """
    if not OUT.is_file():
        return False
    try:
        return OUT.stat().st_mtime >= ONNX.stat().st_mtime
    except OSError:
        return False


def archive(name: str) -> None:
    """Keep the previous verdict next to the new one, named by the day it was measured."""
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = OUT.with_name(f"{OUT.stem}.{stamp}.json")
        target.write_text(OUT.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"archived the previous verdict -> {target}")
    except OSError as exc:
        print(f"could not archive the previous verdict: {exc}")


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)

    if verdict_is_current():
        print(f"verdict already exists and matches the current ONNX: {OUT}")
        return 0
    if not ONNX.is_file():
        print(f"no ONNX yet ({ONNX.name}) — waiting")
        return 0

    age = time.time() - ONNX.stat().st_mtime
    if age < ONNX_SETTLE_S:
        print(f"ONNX is only {age:.0f}s old — waiting for the export to settle")
        return 0
    if age > 24 * 3600:
        print(f"ONNX is {age / 3600:.1f} h old — that is not tonight's policy")
        return 0

    if not acquire_lock():
        return 0
    try:
        if OUT.is_file():
            archive("previous")
        argv = [str(PYTHON), str(VERDICT), "--onnx", str(ONNX), "--task", TASK,
                "--seconds", "120", "--json", str(OUT)]
        with LOG.open("a", encoding="utf-8", errors="replace") as handle:
            handle.write(f"\n==== verdict start {time.strftime('%Y-%m-%dT%H:%M:%S')} ====\n")
            handle.write(" ".join(argv) + "\n")
            handle.flush()
            proc = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT)
            handle.write(f"==== verdict exit {proc.returncode} ====\n")
            handle.flush()
        print(f"verdict exit {proc.returncode} -> {OUT}")
        return proc.returncode
    finally:
        if LOCK.exists():
            try:
                LOCK.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
