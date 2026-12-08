#!/usr/bin/env python3
"""SideRoll 续训：从 08:50 硬截断的 model_3300.pt 接着跑到上游参考的 7398。

为什么是「续训」而不是「重训」——这是查完奖励设计才敢下的结论：

  * 上游的任务配置把「翻过去再站起来」这一段锁在 iter 4600 的 crouch-start 反向
    课程后面。上游自己的注释写着：
        "with the landing gate pre-opened ... which random exploration never reaches
         from a post-roll crouch (z pinned at 0.062 through iter 4600 despite the live
         Gaussian gradient)"
    也就是：iter 4600 之前，鸭子的高度 z 被钉在坐姿高度 0.062 —— 这正是昨晚
    预览片段里「翻倒之后一直侧躺」的样子。
  * 昨晚那版只跑到 iter 3326，离那个拐点还差 1299 次迭代。曲线在 iter 363 就
    plateau 到 ~12，不是奖励权重写错了（配置与上游逐字节相同，761 行零 diff），
    是还没走到上游设计的拐点。
  * mjlab 的 runner 把 common_step_counter 存进 checkpoint（runner.py:73/140），
    所以续训会把课程位置接上（model_3300.pt 里是 79224 = iter 3301），不用重跑
    前 3300 次迭代。

用法：
    python D:\\duck\\setup\\side_roll_resume.py --iters 4100 --envs 3072
    python D:\\duck\\setup\\side_roll_resume.py --iters 200 --envs 3072 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
ORCH_LOG = LOGDIR / "orchestrator.log"
LOCK = DUCK / "share" / "night_new.lock"

TASK = "Mjlab-SideRoll-Flat-MicroDuck"
EXPERIMENT = "microduck_side_roll"
EXPORT_TIMEOUT_S = 900
SAVE_INTERVAL = 100


def now() -> datetime:
    return datetime.now()


def at(hhmm: str) -> datetime:
    hour, minute = (int(p) for p in hhmm.split(":"))
    target = now().replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now():
        target += timedelta(days=1)
    return target


def say(msg: str) -> None:
    line = f"[{now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    try:
        LOGDIR.mkdir(parents=True, exist_ok=True)
        with ORCH_LOG.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def load_state() -> dict:
    if STATE.is_file():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"jobs": {}}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE)


def pid_alive(pid: int) -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                             capture_output=True, text=True, timeout=30).stdout
        return str(pid) in out
    except (OSError, subprocess.SubprocessError):
        return False


def take_lock() -> bool:
    """One training at a time: two of them would put two 3072-env runs on one GPU."""
    if LOCK.is_file():
        held = LOCK.read_text(encoding="utf-8").split()
        if held and held[0].isdigit() and pid_alive(int(held[0])):
            say(f"another orchestrator (pid {held[0]}) holds {LOCK.name} — refusing to start")
            return False
        say(f"stale lock {LOCK.name} (pid {held[0] if held else '?'} is gone) — taking it over")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(f"{os.getpid()} {now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    return True


def gpu_busy() -> bool:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq train.exe", "/NH"],
                         capture_output=True, text=True, timeout=60).stdout
    return "train.exe" in out


def wait_for_gpu(max_minutes: float = 30.0) -> bool:
    deadline = now() + timedelta(minutes=max_minutes)
    while now() < deadline:
        if not gpu_busy():
            return True
        say("GPU busy (train.exe alive) — waiting")
        time.sleep(30)
    return False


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


def newest_run_and_checkpoint(after: float) -> tuple[Path | None, Path | None]:
    """The newest checkpoint of the newest run of the experiment.

    Newest-first, skipping runs that hold no checkpoint: a probe run can leave an
    empty log directory behind, and that directory must not win.
    """
    root = LOGS / EXPERIMENT
    if not root.is_dir():
        return None, None
    runs = sorted((r for r in root.iterdir() if r.is_dir()),
                  key=lambda r: r.stat().st_mtime, reverse=True)
    for run in runs:
        models = sorted(run.glob("model_*.pt"),
                        key=lambda p: int(p.stem.split("_")[-1]))
        if models:
            return run, models[-1]
    return None, None


def kill_leftover_trainers() -> None:
    """A killed launcher can leave the real training process holding VRAM.

    The export builds its env on the GPU, so a zombie at 13 GB would OOM it.
    """
    for _ in range(3):
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq train.exe", "/NH"],
                             capture_output=True, text=True, timeout=60).stdout
        if "train.exe" not in out:
            return
        say("leftover train.exe still alive — terminating it")
        subprocess.run(["taskkill", "/F", "/IM", "train.exe"], capture_output=True, timeout=60)
        time.sleep(5)
    say("train.exe is gone (or refused to die — the export may OOM)")


def gpu_free_mb() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=60).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return -1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--iters", type=int, default=4100,
                    help="ADDITIONAL iterations after the resume (3300 + 4100 ~= upstream's 7398)")
    ap.add_argument("--envs", type=int, default=3072)
    ap.add_argument("--init-checkpoint",
                    default=str(LOGS / EXPERIMENT / "2026-12-06_06-23-10_microduck_side_roll"
                                / "model_3300.pt"),
                    help="the exact checkpoint to continue from (pins it, so a stray "
                         "newer run directory cannot win the resume)")
    ap.add_argument("--hard-stop", default="14:00",
                    help="safety net: the run is cut here so an ONNX still gets exported")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not take_lock():
        return 2
    if not wait_for_gpu():
        say("GPU stayed busy — giving up")
        return 3

    state = load_state()
    rec = state.setdefault("jobs", {}).setdefault(TASK, {})
    rec["status"] = "running"
    rec["envs"] = args.envs
    rec["resumed_from"] = rec.get("checkpoint")
    rec["resume_iters_added"] = args.iters
    rec["started_resume"] = now().isoformat(timespec="seconds")
    save_state(state)

    stamp = now().strftime("%Y%m%d-%H%M")
    log = LOGDIR / f"{stamp}_new_SideRoll_resume.log"

    budget_s = max(600, int((at(args.hard_stop) - now()).total_seconds()))
    say(f"resume: {TASK} +{args.iters} iters x {args.envs} envs "
        f"(hard stop {args.hard_stop}) -> {log.name}")
    if args.dry_run:
        say("dry run — not starting")
        return 0

    argv_train = [
        str(TRAIN), TASK,
        "--env.scene.num-envs", str(args.envs),
        "--agent.max_iterations", str(args.iters),
        "--init-checkpoint", args.init_checkpoint,
        "--agent.save_interval", str(SAVE_INTERVAL),
        "--agent.logger", "tensorboard",
    ]
    code, minutes = run_step(argv_train, log, budget_s)
    rec["minutes"] = dict(rec.get("minutes") or {})
    rec["minutes"]["resume_train"] = round(minutes, 2)
    rec["train_exit"] = code
    rec["train_cut_at_deadline"] = code == 124
    save_state(state)
    say(f"train exit {code} ({minutes:.1f} min)"
        + (" — cut at the hard stop, exporting the newest checkpoint" if code == 124 else ""))

    kill_leftover_trainers()
    for _ in range(12):
        used = gpu_free_mb()
        if used >= 0 and used < 4000:
            break
        time.sleep(5)
    say(f"GPU memory in use: {gpu_free_mb()} MiB")

    run_dir, checkpoint = newest_run_and_checkpoint(after=now().timestamp() - 6 * 3600)
    rec["experiment"] = EXPERIMENT
    rec["run_dir"] = None if run_dir is None else str(run_dir)
    rec["checkpoint"] = None if checkpoint is None else str(checkpoint)
    if checkpoint is None:
        rec.update({"status": "failed_export", "error": "no checkpoint found"})
        save_state(state)
        say("no checkpoint found — skipping export")
        return 1

    ONNXDIR.mkdir(parents=True, exist_ok=True)
    onnx = ONNXDIR / f"{TASK}.onnx"
    old = ONNXDIR / f"{TASK}_iter3300.onnx"
    if onnx.exists() and not old.exists():
        shutil.copy2(onnx, old)
        say(f"kept the 3300 ONNX as {old.name}")

    code, minutes = run_step(
        [str(PYTHON), "scripts/export.py", TASK, "--checkpoint-file", str(checkpoint),
         "--onnx-file", str(onnx)],
        log.with_suffix(".export.log"), EXPORT_TIMEOUT_S)
    rec["minutes"]["resume_export"] = round(minutes, 2)
    rec["export_ok"] = code == 0
    rec["onnx"] = str(onnx) if code == 0 else None
    rec["status"] = "done" if code == 0 else "failed_export"
    rec["finished"] = now().isoformat(timespec="seconds")
    save_state(state)
    say(f"{TASK}: {'done' if code == 0 else 'export FAILED'} -> {onnx}")

    summary = {
        "updated": now().isoformat(timespec="seconds"),
        "plan": "SideRoll resume: 3300 -> ~7400 iters (upstream reference)",
        "by_status": {t: r.get("status") for t, r in state["jobs"].items()},
        "new_policy_gpu_hours": round(
            sum(sum(v for v in (r.get("minutes") or {}).values()
                    if isinstance(v, (int, float))) for r in state["jobs"].values()) / 60.0, 2),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
