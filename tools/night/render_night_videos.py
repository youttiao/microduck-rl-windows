#!/usr/bin/env python3
"""Render a headless video for every policy the night queue has finished.

Reads the night's state through `night_snapshot.py` — the queue's own state
file is only flushed when a job finishes, so it cannot say what is ready right
now — and renders each exported ONNX to `D:\\duck\\logs\\night\\video\\`.

Two names are written for each clip:

* `<family>.mp4` — the name the earlier nights used (`Expressive-Cmu43T01Walk.mp4`);
* `<task id>.mp4` — what `night_publish_handover.py` looks for when it builds
  the `--preview` argument for the publish command.

A clip that already exists is skipped, so this is safe to re-run as the night
goes on.

Runs on CPU: the queue owns the GPU, and a 1-env rollout does not need it.

    python D:\\duck\\share\\tools\\render_night_videos.py
    python D:\\duck\\share\\tools\\render_night_videos.py --only FlamingoCycleHard
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DUCK = Path("D:/duck")
STATE = DUCK / "share" / "night_state_hd1910.json"
QUEUE = DUCK / "share" / "night_queue_hd1910.json"
OUT = DUCK / "logs" / "night" / "video"
LOCK = DUCK / "share" / "render_night_videos.lock"
PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
RENDER = DUCK / "repos" / "microduck_rl" / "scripts" / "render_any.py"


def acquire_lock() -> bool:
    """One render at a time.

    The scheduled task fires every 30 minutes; if a render is still going, the
    next trigger must not start a second one on the same file.
    """
    try:
        if LOCK.exists():
            pid = int(LOCK.read_text(encoding="utf-8").split()[0])
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, timeout=30).stdout
            if str(pid) in out:
                print(f"another render is running (pid {pid}) — nothing to do")
                return False
        LOCK.write_text(f"{os.getpid()}\n", encoding="utf-8")
        return True
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return True  # a broken lock must not stop the renders

sys.path.insert(0, str(Path(__file__).resolve().parent))
import night_snapshot  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="only this family (substring)")
    ap.add_argument("--render-every", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=3.0,
                    help="clip length; 3 s is enough to show the motion and "
                         "keeps the render short enough to finish well inside "
                         "the 30-minute window the scheduled task uses")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--full-episode-for", default="FlamingoCycleHard",
                    help="families whose clip uses the task's own episode "
                         "instead of --seconds (a held pose needs the full "
                         "dwell cycle); empty string disables it")
    ap.add_argument("--timeout", type=float, default=900.0,
                    help="seconds per clip before giving up")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not QUEUE.is_file():
        print(f"error: {QUEUE} is not there yet", file=sys.stderr)
        return 2
    if not acquire_lock():
        return 0
    try:
        return render_all(args)
    finally:
        # The lock must go even if a render crashed, or the next scheduled
        # trigger would skip every render from then on.
        if LOCK.exists():
            try:
                LOCK.unlink()
            except OSError:
                pass


def render_all(args) -> int:
    snapshot = night_snapshot.build(QUEUE, STATE)
    OUT.mkdir(parents=True, exist_ok=True)

    todo = []
    for task_id, rec in sorted(snapshot.items(), key=lambda kv: str(kv[1].get("family"))):
        if not rec.get("onnx"):
            continue
        family = rec.get("family") or task_id
        if args.only and args.only.lower() not in family.lower():
            continue
        out = OUT / f"{family}.mp4"
        alias = OUT / f"{task_id}.mp4"
        onnx_mtime = Path(rec["onnx"]).stat().st_mtime
        fresh = (out.is_file() and out.stat().st_size > 0
                 and out.stat().st_mtime >= onnx_mtime)
        if fresh:
            # The clip is at least as new as the policy it was rendered from, so
            # it is the current one. Make sure the task-id alias is there too.
            if (not alias.is_file() or alias.stat().st_mtime < out.stat().st_mtime):
                shutil.copyfile(out, alias)
            print(f"skip  {family} (already rendered)")
            continue
        # Either there is no clip, or it is older than the policy: an earlier
        # night's clip of the same family (XL330 vs HD-1910) must not be
        # mistaken for tonight's.
        todo.append((task_id, family, rec["onnx"], out, alias))

    if not todo:
        print("nothing to render")
        return 0

    for task_id, family, onnx, out, alias in todo:
        cmd = [str(PYTHON), str(RENDER), task_id, onnx, str(out),
               "--device", args.device, "--render-every", str(args.render_every)]
        # A held-pose policy (the flamingo) flips its posture every 2.5-5 s and
        # ramps for 1 s, so a 3 s clip can miss the whole point of it. The
        # default for those is the task's own episode (10 s for the flamingo).
        seconds = args.seconds
        if args.full_episode_for is not None and args.full_episode_for.lower() in family.lower():
            seconds = 0.0
        if seconds:
            cmd += ["--seconds", str(seconds)]
        print(f"render {family} <- {onnx}", flush=True)
        if args.dry_run:
            print("   " + " ".join(cmd))
            continue
        started = time.time()
        try:
            code = subprocess.run(cmd, cwd=str(DUCK / "repos" / "microduck_rl"),
                                  timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            print(f"   TIMEOUT after {args.timeout}s: {family}", file=sys.stderr)
            continue
        if code != 0:
            print(f"   FAILED (exit {code}): {family}", file=sys.stderr)
            continue
        if out.is_file() and out.stat().st_size > 0:
            # The alias is a copy of the clip next to it; it has to be replaced
            # too, or the older one would still be pointing at the last night.
            shutil.copyfile(out, alias)
        size = out.stat().st_size // 1024 if out.is_file() else 0
        print(f"   done in {time.time() - started:.0f}s -> {out} ({size} KB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
