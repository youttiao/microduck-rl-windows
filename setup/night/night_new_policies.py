#!/usr/bin/env python3
"""Tonight's GPU plan (2026-12-05): the two newly grafted policies, then the queue tail.

Why this exists instead of `night_queue.py` alone:

* `night_queue.json` was generated from the old registry — it contains neither
  `Mjlab-FlamingoCycleHard-Flat-MicroDuck` nor `Mjlab-SideRoll-Flat-MicroDuck`.
* `estimate_minutes()` prices every job with the median cost of the jobs already
  done (expressive, ~67 min / 1000 iters single-process). SideRoll at 10000 iters
  would be priced at ~1009 min with 2 workers and the scheduler would refuse to
  start it, even though it really costs ~370 min.
* Both new tasks use `MICRODUCK_STANDUP_ROBOT_CFG` (the allcollisions model). That is
  the same model VelStand used when it OOM'd last night with two 4096-env workers, so
  the two new tasks run SEQUENTIALLY, not concurrently.

Order: FlamingoCycleHard (3000 iters) -> SideRoll (10000 iters) -> queue tail.
Each job: smoke (64 envs / 5 iters) -> long run -> ONNX export.
SideRoll's long run is capped at 08:50 so a slow run still yields a checkpoint to export.
State is written after every step to D:\\duck\\share\\night_state_new.json.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

DUCK = Path("D:/duck")
REPO = DUCK / "repos" / "microduck_rl"
TRAIN = REPO / ".venv" / "Scripts" / "train.exe"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
LOGS = REPO / "logs" / "rsl_rl"
LOGDIR = DUCK / "logs" / "night"
ONNXDIR = LOGDIR / "onnx"
STATE = DUCK / "share" / "night_state_new.json"
SUMMARY = DUCK / "share" / "night_summary_new.json"
QUEUE = DUCK / "setup" / "night_queue.py"
ORCH_LOG = LOGDIR / "orchestrator.log"
LOCK = DUCK / "share" / "night_new.lock"

SMOKE_ENVS = 64
SMOKE_ITERS = 5
SMOKE_TIMEOUT_S = 900
EXPORT_TIMEOUT_S = 900
HARD_STOP = "08:50"          # SideRoll's long run is cut here so an ONNX still gets exported
DEADLINE = "09:00"
SAVE_INTERVAL = 100

JOBS = [
    {
        "task_id": "Mjlab-FlamingoCycleHard-Flat-MicroDuck",
        "family": "FlamingoCycleHard",
        "iters": 3000,
        "envs": 4096,
        "repo": "microduck-flamingo-cycle",
    },
    {
        "task_id": "Mjlab-SideRoll-Flat-MicroDuck",
        "family": "SideRoll",
        "iters": 10000,
        "envs": 4096,
        "repo": "microduck-side-roll-right",
    },
]


def now() -> datetime:
    return datetime.now()


def at(hhmm: str) -> datetime:
    hour, minute = (int(p) for p in hhmm.split(":"))
    target = now().replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now():
        target += timedelta(days=1)
    return target


def load_state() -> dict:
    if STATE.is_file():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"jobs": {}}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE)


def say(msg: str) -> None:
    line = f"[{now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    try:
        LOGDIR.mkdir(parents=True, exist_ok=True)
        with ORCH_LOG.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def pid_alive(pid: int) -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                             capture_output=True, text=True, timeout=30).stdout
        return str(pid) in out
    except (OSError, subprocess.SubprocessError):
        return False


def take_lock(lock_path: Path | None = None) -> bool:
    """One orchestrator at a time: two of them would put two 4096-env runs on one GPU."""
    path = lock_path or LOCK
    if path.is_file():
        held = path.read_text(encoding="utf-8").split()
        if held and held[0].isdigit() and pid_alive(int(held[0])):
            say(f"another orchestrator (pid {held[0]}) holds {path.name} — refusing to start")
            return False
        say(f"stale lock {path.name} (pid {held[0] if held else '?'} is gone) — taking it over")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{os.getpid()} {now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    return True


def gpu_busy() -> bool:
    """True while any training process is alive (the user's own runs included)."""
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq train.exe", "/NH"],
                         capture_output=True, text=True, timeout=60).stdout
    return "train.exe" in out


def wait_for_gpu(max_minutes: float = 90.0) -> bool:
    deadline = now() + timedelta(minutes=max_minutes)
    while now() < deadline:
        if not gpu_busy():
            return True
        say("GPU busy (train.exe alive) — waiting")
        time.sleep(30)
    return False


def experiment_name(task: str) -> str | None:
    code = (
        "import mjlab_microduck.tasks\n"
        "from mjlab.tasks.registry import load_rl_cfg\n"
        f"print(load_rl_cfg({task!r}).experiment_name)\n"
    )
    try:
        done = subprocess.run([str(PYTHON), "-c", code], cwd=REPO,
                              capture_output=True, text=True, timeout=600)
        return done.stdout.strip().splitlines()[-1]
    except (subprocess.SubprocessError, IndexError):
        return None


def newest_checkpoint(experiment: str | None, after: float):
    root = LOGS / experiment if experiment else None
    if root is None or not root.is_dir():
        return None, None
    best_run, best_mtime = None, after
    for run in root.iterdir():
        if not run.is_dir():
            continue
        for model in run.glob("model_*.pt"):
            mtime = model.stat().st_mtime
            if mtime >= best_mtime:
                best_mtime, best_run = mtime, run
    if best_run is None:
        return None, None
    models = list(best_run.glob("model_*.pt"))
    if not models:
        return best_run, None
    return best_run, max(models, key=lambda p: int(re.findall(r"(\d+)", p.stem)[-1]))


def run_step(argv: list[str], log: Path, timeout_s: int) -> tuple[int, float]:
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log.open("w", encoding="utf-8", errors="replace") as handle:
        handle.write(f"# {' '.join(argv)}\n# started {now().isoformat(timespec='seconds')}\n\n")
        handle.flush()
        try:
            code = subprocess.run(argv, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT,
                                  timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            handle.write(f"\n# TIMEOUT after {timeout_s}s — exporting the newest checkpoint\n")
            code = 124
    return code, (time.time() - started) / 60.0


def run_job(job: dict, state: dict) -> None:
    task = job["task_id"]
    record = state["jobs"].setdefault(task, {"family": job["family"], "iters": job["iters"],
                                             "envs": job["envs"], "minutes": {}})
    record["started"] = now().isoformat(timespec="seconds")
    stamp = now().strftime("%Y%m%d-%H%M")
    log = LOGDIR / f"{stamp}_new_{job['family']}.log"
    record["log"] = str(log)
    save_state(state)

    say(f"{task} — smoke")
    code, minutes = run_step(
        [str(TRAIN), task, "--env.scene.num-envs", str(SMOKE_ENVS),
         "--agent.max_iterations", str(SMOKE_ITERS), "--agent.logger", "tensorboard"],
        log.with_suffix(".smoke.log"), SMOKE_TIMEOUT_S)
    record["minutes"]["smoke"] = round(minutes, 2)
    record["smoke_ok"] = code == 0
    if code != 0:
        record.update({"status": "failed_smoke", "error": f"smoke exit {code}"})
        save_state(state)
        say(f"    {task}: smoke FAILED (exit {code}) — {log.with_suffix('.smoke.log')}")
        return
    say(f"    {task}: smoke ok ({minutes:.1f} min) — training {job['iters']}x{job['envs']}")

    started = time.time()
    stop = at(HARD_STOP)
    budget_s = max(600, int((stop - now()).total_seconds()))
    code, minutes = run_step(
        [str(TRAIN), task, "--env.scene.num-envs", str(job["envs"]),
         "--agent.max_iterations", str(job["iters"]),
         "--agent.save_interval", str(SAVE_INTERVAL), "--agent.logger", "tensorboard"],
        log, budget_s)
    record["minutes"]["train"] = round(minutes, 2)
    record["train_exit"] = code
    record["train_ok"] = code == 0
    record["train_cut_at_deadline"] = code == 124
    save_state(state)
    say(f"    {task}: train exit {code} ({minutes:.1f} min)"
        + (" — cut at the hard stop, exporting the newest checkpoint" if code == 124 else ""))

    experiment = experiment_name(task)
    record["experiment"] = experiment
    run_dir, checkpoint = newest_checkpoint(experiment, started)
    record["run_dir"] = None if run_dir is None else str(run_dir)
    record["checkpoint"] = None if checkpoint is None else str(checkpoint)
    if checkpoint is None:
        record.update({"status": "failed_export", "error": "no checkpoint found"})
        save_state(state)
        say(f"    {task}: no checkpoint found — skipping export")
        return

    ONNXDIR.mkdir(parents=True, exist_ok=True)
    onnx = ONNXDIR / f"{task}.onnx"
    code, minutes = run_step(
        [str(PYTHON), "scripts/export.py", task, "--checkpoint-file", str(checkpoint),
         "--onnx-file", str(onnx)], log.with_suffix(".export.log"), EXPORT_TIMEOUT_S)
    record["minutes"]["export"] = round(minutes, 2)
    record["export_ok"] = code == 0
    record["onnx"] = str(onnx) if code == 0 else None
    record["status"] = "done" if code == 0 else "failed_export"
    record["finished"] = now().isoformat(timespec="seconds")
    record["publish"] = (f"python scripts/publish_from_run.py {run_dir} "
                         f"--repo youttiao/{job['repo']} --render-preview --no-private --force")
    save_state(state)
    say(f"    {task}: {record['status']} in {sum(record['minutes'].values()):.1f} min"
        f" -> {record['onnx']}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default=None,
                        help="run just this family (e.g. SideRoll); default runs every job")
    parser.add_argument("--no-wait", action="store_true",
                        help="start even while another training holds the GPU (second worker)")
    parser.add_argument("--no-tail", action="store_true",
                        help="skip the night_queue.py tail when the jobs are done")
    parser.add_argument("--lock", type=Path, default=None, help="lock file for this instance")
    parser.add_argument("--envs", type=int, default=None,
                        help="override the env count (a second worker needs less VRAM than 4096)")
    args = parser.parse_args()

    lock_path = args.lock or (LOCK if not args.only else LOCK.with_name(f"night_new_{args.only.lower()}.lock"))
    if not take_lock(lock_path):
        return 3

    jobs = [j for j in JOBS if args.only is None or j["family"] == args.only]
    if not jobs:
        say(f"--only {args.only} matched no job")
        return 2
    if args.envs:
        for job in jobs:
            job["envs"] = args.envs
        say(f"env count overridden to {args.envs}")
    say("plan: " + " -> ".join(j["family"] for j in jobs) + ("" if args.no_tail else " -> queue tail"))
    state = load_state()

    if not args.no_wait and not wait_for_gpu():
        say("GPU never freed up — giving up")
        return 2

    for job in jobs:
        if state["jobs"].get(job["task_id"], {}).get("status") == "done":
            say(f"{job['task_id']} already done — skipping")
            continue
        if now() >= at(DEADLINE) - timedelta(minutes=20):
            say("too close to the deadline to start another policy — going to the queue tail")
            break
        run_job(job, state)

    left = (at(DEADLINE) - now()).total_seconds() / 60.0
    say(f"queue tail: {left:.0f} min left before {DEADLINE}")
    if left > 30 and not args.no_tail:
        tail = subprocess.run(
            [str(PYTHON), str(QUEUE), "--deadline", DEADLINE, "--workers", "1"],
            cwd=REPO)
        say(f"queue tail exit {tail.returncode}")

    gpu_minutes = sum(sum(r.get("minutes", {}).values()) for r in state["jobs"].values())
    summary = {
        "updated": now().isoformat(timespec="seconds"),
        "plan": "FlamingoCycleHard 3000 iters -> SideRoll 10000 iters -> queue tail",
        "by_status": {t: r.get("status", "?") for t, r in state["jobs"].items()},
        "new_policy_gpu_hours": round(gpu_minutes / 60.0, 2),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    say(json.dumps(summary, ensure_ascii=False))
    lock_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
