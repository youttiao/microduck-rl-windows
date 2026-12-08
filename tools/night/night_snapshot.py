#!/usr/bin/env python3
"""Rebuild tonight's real state from what is on disk.

The queue's state file (`night_state_hd1910.json`) is written by the queue
process itself, and the running process only flushes it when a job finishes.
A job that is still training is therefore invisible in it, and if the machine
reboots the night's bookkeeping is lost entirely — the file still described
12-04/12-05 at 01:20 on 12-08 while two HD-1910 jobs were 300 iterations in.

The logs are on disk and survive a reboot, so this module rebuilds the truth
from them:

* the **queue file** says what was supposed to run (task, family, class, iters);
* the **log directory** says what actually ran — the newest log per task wins,
  because a job that was restarted leaves the aborted run's log behind;
* the **ONNX directory** says which job finished its export step;
* the **state file** is used for the timings the queue measured, when it has a
  record for that task.

Status vocabulary (deliberately explicit — "done" means trained AND exported):

    done                    training reached the last iteration AND the ONNX exists
    train_done_export_failed training finished, the export step did not
    running                 the log is still being written
    interrupted             it ran and stopped without finishing; the queue retries it
    pending                 it has not started yet
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

DUCK = Path("D:/duck")
LOGS = DUCK / "logs" / "night"
ONNXDIR = LOGS / "onnx"

ITER = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
MEAN_REWARD = re.compile(r"^\s*Mean reward:\s+(-?[\d.]+)")
EP_LEN = re.compile(r"^\s*Mean episode length:\s+(-?[\d.]+)")
ELAPSED = re.compile(r"^\s*Time elapsed:\s+(\d+):(\d+):(\d+)")

# The queue names its logs `<stamp>_<order>_<task id>.log`. The probe logs I wrote
# by hand (`rollerstandup_fix_probe_*`, `hd1910_smoke_*`) match a loose glob but
# are not queue runs, so the name has to be checked exactly.
QUEUE_LOG = re.compile(r"^\d{8}-\d{4}_\d+_(.+)\.log$")

# A log is still being written if it changed within this many seconds.
RUNNING_WINDOW_S = 300


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def parse_log(path: Path) -> dict:
    """The last finished iteration of one training log, plus its scalars."""
    iteration = total = None
    reward = length = None
    elapsed_s = None
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}
    for line in text.splitlines():
        m = ITER.search(line)
        if m:
            iteration, total = int(m.group(1)), int(m.group(2))
            reward = length = None  # a new block starts; the old scalars are stale
            continue
        m = MEAN_REWARD.match(line)
        if m:
            reward = float(m.group(1))
            continue
        m = EP_LEN.match(line)
        if m:
            length = float(m.group(1))
            continue
        m = ELAPSED.match(line)
        if m:
            elapsed_s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    return {"iteration": iteration, "total": total, "mean_reward": reward,
            "episode_length": length, "elapsed_s": elapsed_s}


def newest_log(task_id: str) -> Path | None:
    """The newest training log for one task (smoke/export logs are separate)."""
    candidates = [p for p in LOGS.glob(f"*_{task_id}.log")
                  if p.is_file() and not p.name.endswith((".smoke.log", ".export.log"))
                  and QUEUE_LOG.match(p.name)]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def side_log(task_id: str, suffix: str) -> Path | None:
    """The newest `.smoke.log` / `.export.log` for one task."""
    candidates = [p for p in LOGS.glob(f"*_{task_id}.{suffix}.log")
                  if p.is_file() and QUEUE_LOG.match(p.name)]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _wall_minutes(path: Path | None) -> float:
    """How long that log's process was alive: mtime - creation time."""
    if path is None or not path.is_file():
        return 0.0
    st = path.stat()
    return max(0.0, (st.st_mtime - st.st_ctime) / 60.0)


def build(queue_path: Path, state_path: Path) -> dict:
    """One record per queue job, rebuilt from disk."""
    queue = load(queue_path).get("jobs", [])
    state = load(state_path).get("jobs", {})
    now = datetime.now().timestamp()

    out: dict[str, dict] = {}
    for job in queue:
        task = job["task_id"]
        rec = state.get(task, {})
        log = newest_log(task)
        smoke_log = side_log(task, "smoke")
        export_log = side_log(task, "export")
        parsed = parse_log(log) if log else {}

        onnx = ONNXDIR / f"{task}.onnx"
        onnx_ok = onnx.is_file()
        iteration = parsed.get("iteration")
        total = parsed.get("total") or job.get("iters")
        train_done = iteration is not None and total is not None and iteration + 1 >= total

        # The export step takes about 15 seconds. During that window the
        # training is finished but the ONNX is not there yet, and calling it a
        # failure would be wrong. A fresh export log means it is running.
        exporting = False
        if export_log is not None and train_done and not onnx_ok:
            age = now - export_log.stat().st_mtime
            exporting = age <= 600

        if train_done and onnx_ok:
            status = "done"
        elif train_done and exporting:
            status = "exporting"
        elif train_done:
            status = "train_done_export_failed"
        elif log is None:
            status = "pending"
        elif (now - log.stat().st_mtime) <= RUNNING_WINDOW_S:
            status = "running"
        else:
            status = "interrupted"

        # The queue's own measurements win when it has them; otherwise the log
        # timestamps are the best available estimate of card time.
        minutes = dict(rec.get("minutes") or {})
        if not minutes.get("train") and log is not None:
            minutes["train"] = round(_wall_minutes(log), 2)
        if not minutes.get("smoke") and smoke_log is not None:
            minutes["smoke"] = round(_wall_minutes(smoke_log), 2)
        if not minutes.get("export") and export_log is not None:
            minutes["export"] = round(_wall_minutes(export_log), 2)

        out[task] = {
            "task_id": task,
            "family": job.get("family"),
            "class": job.get("class"),
            "order": job.get("order"),
            "iters": job.get("iters"),
            "envs": job.get("envs"),
            "repo": job.get("repo"),
            "base_task_id": job.get("base_task_id", task),
            "status": status,
            "state_status": rec.get("status"),
            "error": rec.get("error"),
            "log": str(log) if log else None,
            "smoke_log": str(smoke_log) if smoke_log else None,
            "export_log": str(export_log) if export_log else None,
            "run_dir": rec.get("run_dir"),
            "checkpoint": rec.get("checkpoint"),
            "resumed_from": rec.get("resumed_from"),
            "resumed_at_iteration": rec.get("resumed_at_iteration"),
            "onnx": str(onnx) if onnx_ok else None,
            "minutes": minutes,
            "gpu_minutes": round(sum(minutes.values()), 2),
            "iteration": iteration,
            "total_iterations": total,
            "mean_reward": parsed.get("mean_reward"),
            "episode_length": parsed.get("episode_length"),
            "elapsed_s": parsed.get("elapsed_s"),
        }
    return out


def gpu_hours(records: dict) -> tuple[float, float]:
    """(pure training hours, hours including smoke and export)."""
    train = sum(r["minutes"].get("train", 0.0) for r in records.values())
    total = sum(r["gpu_minutes"] for r in records.values())
    return train / 60.0, total / 60.0


def wall_clock_hours(records: dict) -> float:
    """From the first training start to now — the real elapsed time.

    This is the other half of `gpu_hours`: the queue runs two jobs at once on
    one card, so the card time is roughly double the wall clock.
    """
    starts = []
    for rec in records.values():
        log = rec.get("log")
        if not log:
            continue
        path = Path(log)
        if path.is_file():
            starts.append(path.stat().st_ctime)
    if not starts:
        return 0.0
    return max(0.0, (datetime.now().timestamp() - min(starts)) / 3600.0)


def next_pending(records: dict) -> str | None:
    """The next job the queue will pick up: not done, not running."""
    for task, rec in sorted(records.items(), key=lambda kv: (kv[1].get("order") or 0, kv[0])):
        if rec["status"] in ("pending", "interrupted"):
            return task
    return None


if __name__ == "__main__":
    import sys

    queue_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DUCK / "share" / "night_queue_hd1910.json"
    state_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DUCK / "share" / "night_state_hd1910.json"
    snapshot = build(queue_path, state_path)
    train_h, total_h = gpu_hours(snapshot)
    print(f"{len(snapshot)} job(s) · train {train_h:.2f} h · total {total_h:.2f} h")
    for task, rec in snapshot.items():
        if rec["status"] == "pending":
            continue
        it = "—" if rec["iteration"] is None else f"{rec['iteration'] + 1}/{rec['total_iterations']}"
        print(f"[{rec['status']:>10}] {rec['family']}  {it}  "
              f"reward={rec['mean_reward']}  gpu={rec['gpu_minutes']} min")
    print(f"next pending: {next_pending(snapshot)}")
