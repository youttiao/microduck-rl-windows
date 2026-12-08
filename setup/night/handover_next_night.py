"""Hand the night over to the next queue, and arm the scheduled tasks for it.

Why this exists: the night ends at 09:00 and the next night starts at 00:30 the
next day. Nobody is guaranteed to be awake in between, so the handover has to
be able to run itself: it points the queue pointer at the next night's queue
and rebuilds the scheduled tasks (queue watchdog, video rendering, flamingo
verdict, publish plan, closing report, and itself) for that night.

What it does, in order:

1. checks that the pointer still points at tonight's queue (if it already points
   at the next one, this is a no-op — the script is idempotent);
2. writes the pointer file **with Python** (PowerShell's ``Set-Content -Encoding
   UTF8`` writes a BOM, and a BOM makes ``json.loads`` fail, which used to fall
   back silently to the wrong queue);
3. rebuilds the scheduled tasks with explicit start/end times.

The queue itself is not started here: the ``MicroDuckNight`` task fires at
00:30 and the runner's 09:00 guard makes the daytime triggers no-ops.

    python D:\\duck\\setup\\handover_next_night.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

DUCK = Path("D:/duck")
PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"

POINTER = DUCK / "share" / "night_active_queue.json"
TONIGHT_QUEUE = DUCK / "share" / "night_queue_hd1910.json"
NEXT_QUEUE = DUCK / "share" / "night_queue_hd1910_next.json"
STATE = DUCK / "share" / "night_state_hd1910.json"
LOG = DUCK / "logs" / "night" / "queue_hd1910.log"

RUNNER = DUCK / "setup" / "night_queue_runner.py"
HANDOVER = DUCK / "setup" / "handover_next_night.py"
TOOLS = DUCK / "share" / "tools"
VERDICT_RUNNER = DUCK / "setup" / "run_flamingo_verdict.py"
PUBLISH_PLAN_RUNNER = DUCK / "setup" / "refresh_publish_plan.py"
SIDE_GATE_RUNNER = DUCK / "setup" / "run_flamingo_side_gate.py"


def schtasks(*args: str) -> tuple[int, str]:
    proc = subprocess.run(["schtasks", *args], capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be done, change nothing")
    args = ap.parse_args(argv)

    if not NEXT_QUEUE.is_file():
        print(f"no next queue at {NEXT_QUEUE} — nothing to hand over to")
        return 1

    try:
        pointer = json.loads(POINTER.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        pointer = {}
    current = pointer.get("queue")
    already = bool(current) and Path(current).resolve() == NEXT_QUEUE.resolve()
    if current and not already and Path(current).resolve() != TONIGHT_QUEUE.resolve():
        print(f"warning: the pointer points at {current}, which is neither "
              f"tonight's nor the next queue — leaving it alone")
        return 1

    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    night = today + timedelta(days=1)          # the night that starts next
    day_after = night + timedelta(days=1)       # the morning the next night ends

    def clock(when: datetime, hhmm: str) -> str:
        """schtasks only takes HH:mm for /ST on this machine."""
        return hhmm

    def end(when: datetime) -> str:
        """schtasks only takes yyyy/mm/dd for /ED on this machine."""
        return when.strftime("%Y/%m/%d")

    tasks: list[tuple[str, list[str]]] = [
        # The queue watchdog: every 30 minutes (the /ST time only seeds the
        # pattern, the trigger repeats around the clock), from now until the end
        # of the day after the next night. The runner's 09:00 guard turns the
        # daytime triggers into no-ops; after midnight the queue starts.
        ("MicroDuckNight", [
            "/Create", "/TN", "MicroDuckNight",
            "/TR", f'"{PYTHON}" "{RUNNER}"',
            "/SC", "MINUTE", "/MO", "30",
            "/ST", clock(night, "00:30"), "/ED", end(day_after), "/F"]),
        # Video rendering: only during the night.
        ("MicroDuckNightVideos", [
            "/Create", "/TN", "MicroDuckNightVideos",
            "/TR", f'"{PYTHON}" "{TOOLS / "render_night_videos.py"}"',
            "/SC", "MINUTE", "/MO", "30",
            "/ST", clock(night, "02:15"), "/ED", end(night), "/F"]),
        # The flamingo verdict: re-runs whenever the ONNX is newer than the
        # verdict JSON, so a re-trained flamingo is measured automatically.
        ("MicroDuckFlamingoVerdict", [
            "/Create", "/TN", "MicroDuckFlamingoVerdict",
            "/TR", f'"{PYTHON}" "{VERDICT_RUNNER}"',
            "/SC", "MINUTE", "/MO", "20",
            "/ST", clock(night, "05:50"), "/ED", end(night), "/F"]),
        # The publish plan: a reference list only — publishing is another session.
        ("MicroDuckPublishPlan", [
            "/Create", "/TN", "MicroDuckPublishPlan",
            "/TR", f'"{PYTHON}" "{PUBLISH_PLAN_RUNNER}"',
            "/SC", "MINUTE", "/MO", "30",
            "/ST", clock(night, "06:00"), "/ED", end(night), "/F"]),
        # The flamingo per-side gate: every 40 minutes it measures the newest
        # checkpoint's swing-foot clearance per side, so a policy that latched
        # onto one side is seen while there is still budget to spend on it.
        ("MicroDuckFlamingoSideGate", [
            "/Create", "/TN", "MicroDuckFlamingoSideGate",
            "/TR", f'"{PYTHON}" "{SIDE_GATE_RUNNER}"',
            "/SC", "MINUTE", "/MO", "40",
            "/ST", clock(night, "01:00"), "/ED", end(night), "/F"]),
        # The closing report: every day at 09:05, and the file it writes is
        # named after the day (the day the night ends is the day's name).
        ("MicroDuckNightReport", [
            "/Create", "/TN", "MicroDuckNightReport",
            "/TR", f'"{PYTHON}" "{TOOLS / "night_final_report.py"}"',
            "/SC", "DAILY", "/ST", clock(night, "09:05"), "/F"]),
        # This script again, for the night after that one.
        ("MicroDuckNightHandover", [
            "/Create", "/TN", "MicroDuckNightHandover",
            "/TR", f'"{PYTHON}" "{HANDOVER}"',
            "/SC", "DAILY", "/ST", clock(night, "09:10"), "/F"]),
    ]

    print(f"next night: {night:%Y-%m-%d} 00:30 → {day_after:%Y-%m-%d} 09:00")
    print(f"queue: {NEXT_QUEUE.name}  (state {STATE.name})")
    for name, argv_tasks in tasks:
        cmd = "schtasks " + " ".join(argv_tasks)
        if args.dry_run:
            print(f"  [dry-run] {name}: {cmd}")
            continue
        try:
            code, out = schtasks(*argv_tasks)
        except OSError as exc:
            code, out = 1, str(exc)
        flag = "ok " if code == 0 else "FAIL"
        print(f"  [{flag}] {name}: {out}")

    if args.dry_run:
        print("[dry-run] pointer not written")
        return 0

    # The pointer goes last: until it points at the next queue, the runner keeps
    # using tonight's queue, which is the safe direction to fail in.
    payload = {"queue": str(NEXT_QUEUE), "state": str(STATE), "log": str(LOG)}
    if already:
        print(f"pointer already points at {NEXT_QUEUE.name} — left as it is")
    else:
        POINTER.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"pointer -> {POINTER} (no BOM)")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
