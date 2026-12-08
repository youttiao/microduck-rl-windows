#!/usr/bin/env python3
"""Run the training queue overnight, one job at a time, and stop at a deadline.

    python night_queue.py                       # run until 09:00 Beijing
    python night_queue.py --dry-run             # print the plan, touch nothing
    python night_queue.py --deadline 08:30      # stop starting jobs that would overrun
    python night_queue.py --max-jobs 3          # only three jobs (a rehearsal)
    python night_queue.py --only-class C        # just the phase family

Per job: **smoke (64 envs / 5 iters) → long run (envs×iters from the queue) → ONNX export**.
A job that fails its smoke test is recorded and skipped; the queue keeps going. State is
written after every step, so an interrupted night resumes where it stopped.

Two things this deliberately does NOT do:

* **It does not publish.** `publish_from_run.py` uploads to the Hugging Face Hub and there is no
  token on this machine. The exported `.onnx` is left in `logs/night/onnx/` for `robotctl policy
  load`, and the publish command is written into the state file for later.
* **It does not use `uv run`.** Every `uv run` re-checks the lock file over the network, and this
  machine's GitHub/PyPI path has been stalling. The venv's own `train.exe` is called directly.

`train.ps1` cannot be used here either: PowerShell's execution policy is Restricted on this
machine, so `.ps1` files do not run at all.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

DUCK = Path("D:/duck")
REPO = DUCK / "repos" / "microduck_rl"
TRAIN = REPO / ".venv" / "Scripts" / "train.exe"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
LOGS = REPO / "logs" / "rsl_rl"
QUEUE = DUCK / "share" / "night_queue.json"
STATE = DUCK / "share" / "night_state.json"
SUMMARY = DUCK / "share" / "night_summary.json"
LOGDIR = DUCK / "logs" / "night"
ONNXDIR = LOGDIR / "onnx"
LOCK = DUCK / "share" / "night_queue.lock"

SMOKE_ENVS = 64
SMOKE_ITERS = 5
SMOKE_TIMEOUT_S = 900
# Measured on this machine (RTX 5080 Laptop, 4096 envs, Cmu43T01Walk): 2.9-3.1 s per iteration,
# so 1000 iterations is ~50 minutes. Used only until a real job has been timed.
DEFAULT_MIN_PER_1000 = 50.0

#: A job that was in flight when the machine died is continued from its newest
#: checkpoint instead of being trained from scratch. The states that mean "the
#: process vanished" are the ones a crash or a reboot leaves behind; a job that
#: finished or failed keeps its own history and starts fresh.
RESUME_STATUSES = {"running", "interrupted", "resuming"}
#: Only a job started this recently may be continued. Anything older belongs to
#: an earlier night and is not part of this queue's plan. A job can legitimately
#: run for eight hours (flamingo is 4500 iterations), so the window has to be
#: longer than one job.
RESUME_MAX_AGE_H = 12.0


def now() -> datetime:
    return datetime.now()


def load_json(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def deadline_at(hhmm: str) -> datetime:
    hour, minute = (int(part) for part in hhmm.split(":"))
    target = now().replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now():
        target += timedelta(days=1)
    return target


def contention_for(workers: int) -> float:
    """How much slower one job runs when `workers` of them share the GPU.

    Measured on this machine: one 4096-env process does ~32k steps/s at 51-66% GPU utilisation;
    two together do ~49k (1.54x), so each one runs ~1.5x slower. Three would need 20 GB of the
    16 GB card, so two is the ceiling.
    """
    return 1.0 + 0.5 * (max(1, workers) - 1)


def minutes_per_1000(state: dict) -> float:
    """The measured cost of 1000 iterations in a SINGLE-process run, from the jobs already done."""
    samples = [
        job["minutes"]["train"] / (job["iters"] / 1000.0) / contention_for(job.get("workers", 1))
        for job in state.get("jobs", {}).values()
        if job.get("status") == "done" and job.get("minutes", {}).get("train")
    ]
    if not samples:
        return DEFAULT_MIN_PER_1000
    samples.sort()
    return samples[len(samples) // 2]


def minutes_per_1000_by_family(state: dict) -> dict:
    """The same measurement, per action family.

    The families are NOT alike: on 2026-12-08 the flamingo ran at 68 min per
    1000 iterations (4500 iterations in 306 min) while Cmu43T01Walk ran at 120
    (1000 in 120.2 min) — a factor of 1.8 between two jobs of the same night,
    with the same two workers on the same card. Estimating a job from the
    global median therefore misprices it by that factor, and a mispriced job
    is either skipped while it would have fitted or started when it would not.
    A family that has been measured before is priced from its own measurement.
    """
    buckets: dict[str, list[float]] = {}
    for job in state.get("jobs", {}).values():
        if job.get("status") != "done" or not job.get("minutes", {}).get("train"):
            continue
        family = job.get("family")
        if not family:
            continue
        buckets.setdefault(family, []).append(
            job["minutes"]["train"] / (job["iters"] / 1000.0)
            / contention_for(job.get("workers", 1)))
    return {family: sorted(vals)[len(vals) // 2]
            for family, vals in buckets.items() if vals}


def rate_for(job: dict, per_1000: float, per_family: dict) -> float:
    """The rate to price this job with: its own family if it was measured."""
    return per_family.get(job.get("family"), per_1000)


def estimate_minutes(job: dict, per_1000: float) -> float:
    return 2.0 + job["iters"] / 1000.0 * per_1000 + 1.0  # smoke + train + export


def run_step(argv: list[str], log: Path, timeout_s: int) -> tuple[int, float]:
    """Run one step, stream its output to `log`, return (exit code, minutes)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log.open("w", encoding="utf-8", errors="replace") as handle:
        handle.write(f"# {' '.join(argv)}\n# started {now().isoformat(timespec='seconds')}\n\n")
        handle.flush()
        try:
            code = subprocess.run(argv, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT,
                                  timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            handle.write(f"\n# TIMEOUT after {timeout_s}s\n")
            code = 124
    return code, (time.time() - started) / 60.0


EXPERIMENT_MAP = """
import json
import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.tasks.registry import list_tasks, load_rl_cfg
out = {}
for task in list_tasks():
    try:
        out[task] = load_rl_cfg(task).experiment_name
    except Exception:
        pass
print(json.dumps(out))
"""


def experiment_map() -> dict[str, str]:
    """task id -> the `logs/rsl_rl/<experiment_name>` directory it writes to.

    Every task's `experiment_name` is unique in the registry (that is how `publish` maps a run
    directory back to a task), so this is what keeps two concurrent workers from picking up each
    other's checkpoint. Run in a subprocess: importing the registry here would initialise CUDA in
    the scheduler itself and take memory away from the workers.
    """
    try:
        done = subprocess.run([str(PYTHON), "-c", EXPERIMENT_MAP], cwd=REPO,
                              capture_output=True, text=True, timeout=600)
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (subprocess.SubprocessError, ValueError, IndexError) as exc:
        print(f"warning: could not read the experiment names ({exc})", file=sys.stderr)
        return {}


def newest_checkpoint(experiment: str | None, after: float) -> tuple[Path | None, Path | None]:
    """The newest run directory of `experiment` written since `after`, and its last checkpoint."""
    root = LOGS / experiment if experiment else None
    if root is None or not root.is_dir():
        return None, None
    best_run: Path | None = None
    best_mtime = after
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


def was_in_flight(record: dict) -> bool:
    """Whether this job was in the training step when the machine went down.

    A crash or a reboot leaves the state record exactly as it was written when the
    job started: a start time and the log path, but no verdict and no `train_ok`.
    A job that ran to a verdict (done, failed_smoke, failed_train) is not in
    flight. A record with no status at all is an older queue's in-flight job —
    the status key was only added later, so a missing status is not a verdict.

    The training log is the proof that the training step was reached: it is a
    separate file from the smoke log and only appears once the train command
    starts. A job that died inside the smoke never wrote one, so it has nothing
    to resume.
    """
    if not record or not record.get("started"):
        return False
    status = record.get("status")
    if status is not None and status not in RESUME_STATUSES:
        return False
    if record.get("train_ok") is not None:
        return False
    log = record.get("log")
    if not log:
        return False
    try:
        path = Path(log)
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def resume_candidate(record: dict, experiment: str | None, job: dict,
                     moment: datetime | None = None) -> Path | None:
    """The checkpoint an interrupted job should continue from, or None.

    Guards, in order: the job has to have been in flight and started recently,
    the experiment has to have a checkpoint at all, that checkpoint has to belong
    to *this* attempt (it must be newer than the attempt's start), and it has to
    be from before the end of this job's iteration budget.
    """
    if not was_in_flight(record):
        return None
    try:
        started = datetime.fromisoformat(record["started"])
    except (TypeError, ValueError):
        return None
    if (moment or now()) - started > timedelta(hours=RESUME_MAX_AGE_H):
        return None
    _, checkpoint = newest_checkpoint(experiment, 0)
    if checkpoint is None:
        return None
    try:
        if checkpoint.stat().st_mtime < started.timestamp():
            # The checkpoint belongs to an earlier attempt, not to the one that
            # was interrupted — starting from it would import another run.
            return None
    except OSError:
        return None
    iteration = int(re.findall(r"(\d+)", checkpoint.stem)[-1])
    if iteration >= job["iters"]:
        return None
    return checkpoint


def remaining_iterations(job_iters: int, checkpoint: Path) -> int:
    """How many iterations are left to train after resuming from `checkpoint`.

    rsl_rl restores the iteration counter from the checkpoint and then runs
    `max_iterations` MORE iterations, so the budget has to be what is left of the
    job, not the job's full length.
    """
    done = int(re.findall(r"(\d+)", checkpoint.stem)[-1])
    return max(1, job_iters - done)


def pid_alive(pid: int) -> bool:
    """Whether `pid` is still running (Windows: ask tasklist; elsewhere: signal 0)."""
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, timeout=30).stdout
            return str(pid) in out
        os.kill(pid, 0)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def take_lock() -> bool:
    if LOCK.is_file():
        held = LOCK.read_text(encoding="utf-8").split()
        if held and held[0].isdigit() and pid_alive(int(held[0])):
            print(f"another run (pid {held[0]}) holds {LOCK} — refusing to start", file=sys.stderr)
            return False
        print(f"stale lock {LOCK} (pid {held[0] if held else '?'} is gone) — taking it over",
              file=sys.stderr)
    LOCK.write_text(f"{os.getpid()} {now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    return True


def apply_resets(queue: dict, state: dict) -> list[str]:
    """Forget the finished attempt of a job that asks to be trained from scratch.

    A job can carry `needs_state_reset` because its reward changed: the record
    of the previous attempt must not be mistaken for this one (the queue would
    skip it as "done"), and it must not be resumed from the old checkpoint
    either. The record is only dropped when that attempt is FINISHED — an
    attempt that is still in flight (or was interrupted) keeps its record,
    because that is the attempt the queue resumes from its checkpoint.
    """
    notes: list[str] = []
    for job in queue["jobs"]:
        if not job.get("needs_state_reset"):
            continue
        record = state["jobs"].get(job["task_id"])
        if record is None:
            continue
        if record.get("status") == "running":
            notes.append(f"state kept: {job['task_id']} — an attempt is in flight")
            continue
        state["jobs"].pop(job["task_id"], None)
        notes.append(f"state reset: {job['task_id']} — trained from scratch")
    return notes


def pending_jobs(queue: dict, state: dict, args) -> list[dict]:
    """The jobs this run still has to do."""
    return [
        job for job in queue["jobs"]
        if job["order"] >= args.from_order
        and (args.only_class is None or job["class"] == args.only_class)
        and state["jobs"].get(job["task_id"], {}).get("status") != "done"
    ]


def run_job(job: dict, record: dict, log: Path, est: float, workers: int,
            experiment: str | None, save) -> None:
    """Smoke → train → export for one job, recording every step. Runs in a worker thread."""
    task = job["task_id"]
    # Decided before the record is overwritten: `interrupted_train` looks at the
    # status the previous attempt left behind.
    resume_from = resume_candidate(record, experiment, job)
    record.update({"started": now().isoformat(timespec="seconds"), "log": str(log),
                   "minutes": {}, "repo": job["repo"], "period_s": job.get("period_s"),
                   "workers": workers, "family": job.get("family"), "round": job.get("round"),
                   "status": "running"})
    record.pop("resumed_from", None)
    if resume_from is not None:
        record["resumed_from"] = str(resume_from)
    # Save right away: the state file is the only place that says which job is in
    # flight. Without this, a job that is still training is invisible until it
    # finishes — and if the machine dies, the log path is gone with it.
    save()
    print(f"[{now():%H:%M:%S}] {job['order']:>3} {task} — smoke", flush=True)

    code, minutes = run_step(
        [str(TRAIN), task, "--env.scene.num-envs", str(SMOKE_ENVS),
         "--agent.max_iterations", str(SMOKE_ITERS), "--agent.logger", "tensorboard"],
        log.with_suffix(".smoke.log"), SMOKE_TIMEOUT_S)
    record["minutes"]["smoke"] = round(minutes, 2)
    record["smoke_ok"] = code == 0
    if code != 0:
        record.update({"status": "failed_smoke", "error": f"smoke exit {code}"})
        save()
        print(f"    {task}: smoke FAILED (exit {code}) — see {log.with_suffix('.smoke.log')}",
              flush=True)
        return

    started = time.time()
    # Save again: from here on the job is in the training step, and that is the
    # difference between "died in the smoke" (nothing to resume) and "died while
    # training" (a checkpoint to continue from).
    save()
    print(f"    {task}: smoke ok ({minutes:.1f} min) — training {job['iters']}×{job['envs']}",
          flush=True)
    iterations = job["iters"]
    train_argv = [str(TRAIN), task, "--env.scene.num-envs", str(job["envs"]),
                  "--agent.max_iterations", str(iterations), "--agent.logger", "tensorboard"]
    if resume_from is not None:
        # `--init-checkpoint` loads the checkpoint and restores the iteration counter
        # (the curricula ride along in it), so the run continues where it stopped
        # instead of starting over.
        #
        # `--agent.max_iterations` is how many iterations to RUN, not the total:
        # rsl_rl does `total_it = restored_iteration + max_iterations`
        # (on_policy_runner.py:78). Handing it the full budget here would train
        # 1200..5700 instead of 1200..4500.
        done = int(re.findall(r"(\d+)", resume_from.stem)[-1])
        iterations = remaining_iterations(job["iters"], resume_from)
        record["resumed_at_iteration"] = done
        train_argv[train_argv.index("--agent.max_iterations") + 1] = str(iterations)
        train_argv += ["--init-checkpoint", str(resume_from)]
        print(f"    {task}: RESUMING from {resume_from.name} "
              f"(iteration {done}, {iterations} to go)", flush=True)
    code, minutes = run_step(
        train_argv,
        log, int(max(3600, est * 60 * 3)))
    record["minutes"]["train"] = round(minutes, 2)
    record["train_ok"] = code == 0
    if code != 0:
        record.update({"status": "failed_train", "error": f"train exit {code}"})
        save()
        print(f"    {task}: train FAILED (exit {code}) — see {log}", flush=True)
        return

    run_dir, checkpoint = newest_checkpoint(experiment, started)
    record["run_dir"] = None if run_dir is None else str(run_dir)
    record["checkpoint"] = None if checkpoint is None else str(checkpoint)
    if checkpoint is None:
        record.update({"status": "failed_export", "error": "no checkpoint found"})
        save()
        print(f"    {task}: no checkpoint found — skipping export", flush=True)
        return

    ONNXDIR.mkdir(parents=True, exist_ok=True)
    onnx = ONNXDIR / f"{task}.onnx"
    code, minutes = run_step(
        [str(PYTHON), "scripts/export.py", task, "--checkpoint-file", str(checkpoint),
         "--onnx-file", str(onnx)], log.with_suffix(".export.log"), 900)
    record["minutes"]["export"] = round(minutes, 2)
    record["export_ok"] = code == 0
    record["onnx"] = str(onnx) if code == 0 else None
    record["status"] = "done" if code == 0 else "failed_export"
    if code == 0:
        # Keep a dated copy: the canonical name is per task, so the next night
        # exports over it (flamingo v2 overwrites v1) and the older policy is
        # only recoverable from the published Hub repo.
        try:
            stamp = now().strftime("%Y%m%d")
            archive = ONNXDIR / f"{task}.{stamp}.onnx"
            if not archive.exists():
                shutil.copy2(onnx, archive)
                record["onnx_archive"] = str(archive)
        except OSError as exc:
            print(f"    {task}: could not archive the ONNX ({exc})", flush=True)
    record["finished"] = now().isoformat(timespec="seconds")
    # The publish step is left for later: no Hub token on this machine.
    record["publish"] = (
        f"python scripts/publish_from_run.py {run_dir} --repo youttiao/{job['repo']}"
        + (" --render-preview" if job["class"] == "C" else ""))
    save()
    total = sum(record["minutes"].values())
    print(f"    {task}: done in {total:.1f} min → {onnx if code == 0 else 'export failed'}",
          flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queue", type=Path, default=QUEUE)
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--deadline", default="09:00", help="Beijing time to stop starting jobs")
    parser.add_argument("--max-jobs", type=int, default=0, help="0 = no limit")
    parser.add_argument("--workers", type=int, default=1,
                        help="jobs training at once; 2 is the ceiling on this 16 GB card")
    parser.add_argument("--only-class", default=None, help="A, B, C or S")
    parser.add_argument("--from-order", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true",
                        help="validate the queue against the registry and exit; starts nothing")
    args = parser.parse_args(argv)

    queue = load_json(args.queue, None)
    if queue is None:
        print(f"error: no queue at {args.queue} — run build_night_queue.py first", file=sys.stderr)
        return 2
    state = load_json(args.state, {"jobs": {}})
    deadline = deadline_at(args.deadline)
    per_1000 = minutes_per_1000(state)
    per_family = minutes_per_1000_by_family(state)
    contention = contention_for(args.workers)

    # A job can ask to be trained from scratch even though the state file says
    # it is done — a retrain with a changed reward, for instance. The flag is
    # the queue's own instruction to ignore that record, so it has to be applied
    # BEFORE the pending filter, which would otherwise drop the job.
    #
    # The state FILE is only written by the process that holds the lock: the
    # scheduled task repeats every 30 minutes as a watchdog, and a trigger that
    # finds the queue already running must not drop the running job's
    # bookkeeping (it would lose the "done" record of the flamingo and make a
    # crash resume from scratch instead of from the checkpoint).
    for note in apply_resets(queue, state):
        print(note, flush=True)

    pending = pending_jobs(queue, state, args)

    print(f"queue: {len(queue['jobs'])} jobs · pending: {len(pending)} · "
          f"deadline {deadline:%Y-%m-%d %H:%M} · {args.workers} worker(s) · "
          f"measured {per_1000:.1f} min / 1000 iters (x{contention:.2f} when sharing the GPU)")
    if args.dry_run:
        budget = (deadline - now()).total_seconds() / 60.0 * args.workers
        fits = 0
        for job in pending:
            est = estimate_minutes(job, rate_for(job, per_1000, per_family)) * contention
            ok = est <= budget
            fits += ok
            if ok:
                budget -= est
            flag = " (state reset, from scratch)" if job.get("needs_state_reset") else ""
            print(f"  {job['order']:>3} r{job.get('round', '?')} [{job['class']}] "
                  f"{job['task_id']:<52} {job['iters']}×{job['envs']}  ~{est:5.1f} min"
                  f"  {'fits' if ok else 'SKIP'}{flag}")
        print(f"\n{fits} of {len(pending)} fit before the deadline with {args.workers} worker(s)")
        return 0

    if not pending:
        print("nothing to do")
        return 0

    if args.check:
        # Everything the run depends on, without claiming a single job: every queued task has to
        # resolve to the `logs/rsl_rl/<experiment_name>` directory its checkpoints land in, or the
        # export step would find nothing.
        experiments = experiment_map()
        missing = [job["task_id"] for job in pending if job["task_id"] not in experiments]
        print(f"registry: {len(experiments)} tasks · {len(pending)} pending · "
              f"{len(missing)} without an experiment name")
        for task in missing[:10]:
            print(f"  missing: {task}")
        return 1 if missing else 0

    if not take_lock():
        return 3

    try:
        experiments = experiment_map()
        # This process owns the night: now that the lock is held, the reset of a
        # `needs_state_reset` job is written to the state file.
        if any(job.get("needs_state_reset") for job in queue["jobs"]):
            save_json(args.state, state)
            pending = pending_jobs(queue, state, args)
        claim_lock = threading.Lock()
        state_lock = threading.Lock()
        cursor = {"next": 0, "done": 0}

        def save() -> None:
            with state_lock:
                save_json(args.state, state)

        def worker() -> None:
            while True:
                with claim_lock:
                    if cursor["next"] >= len(pending):
                        return
                    if args.max_jobs and cursor["done"] >= args.max_jobs:
                        print(f"stopping: --max-jobs {args.max_jobs} reached", flush=True)
                        return
                    job = pending[cursor["next"]]
                    cursor["next"] += 1
                # A job that continues from a checkpoint only has to train what is
                # LEFT of its budget, so it is priced with the remaining
                # iterations. Without this a long job that is nearly done is
                # priced as if it had to start over: the 4500-iteration flamingo
                # needed ~450 min against the 415 min left before the 20:00
                # deadline, so it was skipped — while the 2600 iterations that
                # were actually left would have fitted. A job that is skipped
                # like that is not retried: the queue moves on.
                estimate_job = job
                resume_hint = resume_candidate(
                    state["jobs"].get(job["task_id"], {}),
                    experiments.get(job["task_id"]), job)
                if resume_hint is not None:
                    estimate_job = dict(job, iters=remaining_iterations(job["iters"], resume_hint))
                est = estimate_minutes(estimate_job, rate_for(job, per_1000, per_family)) * contention
                left = (deadline - now()).total_seconds() / 60.0
                if est > left:
                    # Skip this job and keep scanning: a later, cheaper job may still fit.
                    # Returning here (the old behaviour) ended the whole night the first time
                    # one job did not fit — that is what idled 57.7 min before 09:00 last night.
                    print(f"skipping: {job['task_id']} needs ~{est:.0f} min, {left:.0f} min left",
                          flush=True)
                    continue
                with state_lock:
                    record = state["jobs"].setdefault(
                        job["task_id"], {"order": job["order"], "class": job["class"],
                                         "iters": job["iters"], "envs": job["envs"]})
                stamp = now().strftime("%Y%m%d-%H%M")
                log = LOGDIR / f"{stamp}_{job['order']:03d}_{job['task_id']}.log"
                run_job(job, record, log, est, args.workers,
                        experiments.get(job["task_id"]), save)
                with claim_lock:
                    if record.get("status") == "done":
                        cursor["done"] += 1

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for future in [pool.submit(worker) for _ in range(max(1, args.workers))]:
                future.result()
    finally:
        LOCK.unlink(missing_ok=True)

    jobs = state["jobs"]
    by_status: dict[str, int] = {}
    for record in jobs.values():
        by_status[record.get("status", "?")] = by_status.get(record.get("status", "?"), 0) + 1
    gpu_minutes = sum(sum(r.get("minutes", {}).values()) for r in jobs.values())
    summary = {
        "updated": now().isoformat(timespec="seconds"),
        "deadline": deadline.isoformat(timespec="seconds"),
        "workers": args.workers,
        "queue_mode": queue.get("mode", "all"),
        "by_status": by_status,
        "gpu_hours_total": round(gpu_minutes / 60.0, 2),
        "next_pending": next((j["task_id"] for j in queue["jobs"]
                              if jobs.get(j["task_id"], {}).get("status") != "done"), None),
        "failed": [t for t, r in jobs.items() if str(r.get("status", "")).startswith("failed")],
    }
    save_json(SUMMARY, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
