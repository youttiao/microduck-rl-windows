#!/usr/bin/env python3
"""Turn the night's training logs into a table sorted by action family.

Reads `D:\\duck\\logs\\night\\*.log` (the long runs — `.smoke.log` / `.export.log` are skipped),
takes the LAST completed learning iteration of each, and pulls out Mean reward plus the tracked
terms (`track_*`, `step_*`, ...). Joins the queue for the family and the state file for the status.

    python D:\\duck\\share\\tools\\night_report.py                 # markdown to stdout
    python D:\\duck\\share\\tools\\night_report.py --json out.json # + full numbers
    python D:\\duck\\share\\tools\\night_report.py --csv out.csv

A log whose job is still training is reported at its last finished iteration, so this is safe to
run mid-night.

`--queue` / `--state` point it at a night's own files (the HD-1910 night uses
`night_queue_hd1910.json` / `night_state_hd1910.json`), and `--since` keeps only the logs
written after that moment — the log directory holds every night's runs, so without it the
table would mix 12-04's XL330 runs into tonight's.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

DUCK = Path("D:/duck")
LOGS = DUCK / "logs" / "night"
QUEUE = DUCK / "share" / "night_queue.json"
STATE = DUCK / "share" / "night_state.json"

ITER = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
SCALAR = re.compile(r"^\s*Mean (reward|episode length|action std):\s+(-?[\d.]+)")
TERM = re.compile(r"^\s*([A-Za-z_]+)/([A-Za-z0-9_]+):\s+(-?[\d.]+)\s*$")
LOG_NAME = re.compile(r"^\d{8}-\d{4}_\d+_(.+)\.log$")

# The tracked terms worth a column each. Anything else is kept in the JSON dump.
CORE = ["track_roll", "track_pitch", "track_yaw", "track_height", "track_head"]


def parse_log(path: Path) -> dict | None:
    """The last completed iteration of one training log."""
    iteration = None
    total = None
    scalars: dict[str, float] = {}
    terms: dict[str, float] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        m = ITER.search(line)
        if m:
            # A new block starts: keep only what the previous one had already collected.
            iteration, total = int(m.group(1)), int(m.group(2))
            scalars, terms = {}, {}
            continue
        m = SCALAR.match(line)
        if m:
            scalars[m.group(1)] = float(m.group(2))
            continue
        m = TERM.match(line)
        if m:
            terms[f"{m.group(1)}/{m.group(2)}"] = float(m.group(3))
    if iteration is None:
        return None
    return {"iteration": iteration, "total_iterations": total, "scalars": scalars, "terms": terms}


def task_of(path: Path) -> str | None:
    m = LOG_NAME.match(path.name)
    return m.group(1) if m else None


def newest_per_task(since: float | None = None) -> list[Path]:
    """The newest training log per task.

    A job that gets restarted leaves its aborted run's log behind — tonight
    `Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910` has three (00:32, 00:49,
    00:51) because the queue was restarted twice. Reporting all three would
    count one job three times, so only the newest log per task is kept.
    """
    best: dict[str, Path] = {}
    for path in LOGS.glob("*.log"):
        if path.name.endswith((".smoke.log", ".export.log")):
            continue
        if since is not None and path.stat().st_mtime < since:
            continue  # an earlier night's run
        task = task_of(path)
        if task is None:
            continue
        current = best.get(task)
        if current is None or path.stat().st_mtime > current.stat().st_mtime:
            best[task] = path
    return sorted(best.values())


def load(path: Path, key: str):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get(key)
    except (OSError, ValueError):
        return None


def collect(queue_path: Path = QUEUE, state_path: Path = STATE,
            since: float | None = None) -> list[dict]:
    queue = {j["task_id"]: j for j in (load(queue_path, "jobs") or [])}
    state = load(state_path, "jobs") or {}
    rows: list[dict] = []
    for path in newest_per_task(since):
        task = task_of(path)
        if task is None:
            continue
        parsed = parse_log(path)
        job = queue.get(task, {})
        rec = state.get(task, {})
        status = rec.get("status")
        if not status:
            # The state file only knows about jobs the queue has finished, so a
            # job that is still training falls back to the log's own state. A
            # log that stopped moving is an INTERRUPTED run (the queue retries
            # it), not a running one.
            if parsed is None:
                status = "no log"
            elif (datetime.now().timestamp() - path.stat().st_mtime) <= 300:
                status = "running"
            else:
                status = "interrupted"
        rows.append({
            "family": job.get("family") or task,
            "task_id": task,
            "class": job.get("class"),
            "order": job.get("order"),
            "status": status,
            "minutes": rec.get("minutes"),
            "onnx": rec.get("onnx"),
            "log": str(path),
            "iteration": None if parsed is None else parsed["iteration"],
            "total_iterations": None if parsed is None else parsed["total_iterations"],
            "mean_reward": None if parsed is None else parsed["scalars"].get("reward"),
            "episode_length": None if parsed is None else parsed["scalars"].get("episode length"),
            "terms": {} if parsed is None else parsed["terms"],
        })
    rows.sort(key=lambda r: (str(r["family"]), str(r["task_id"])))
    return rows


def term(row: dict, name: str) -> float | None:
    return row["terms"].get(f"Episode_Reward/{name}")


# The env runs at 50 Hz, so `episode_length` (steps) / 50 is the episode's wall clock.
STEP_HZ = 50.0


def reward_per_second(row: dict) -> float | None:
    """Mean reward per second of episode.

    `Mean reward` accumulates over the episode, so a 25 s dance scores ~8x a 3 s hmph for the
    same quality. This divides it back out, which is the only way to compare across families.
    """
    reward, length = row["mean_reward"], row["episode_length"]
    if reward is None or not length:
        return None
    return reward / (length / STEP_HZ)


def fmt(value, spec: str = ".4f") -> str:
    return "—" if value is None else format(value, spec)


def markdown(rows: list[dict]) -> str:
    out = ["| 动作族 | 任务 | 状态 | 迭代 | Mean reward | ep len | reward/s | "
           + " | ".join(t.replace("track_", "tr_") for t in CORE) + " |",
           "|---|---|---|---:|---:|---:|---:|" + "---:|" * len(CORE)]
    for r in rows:
        it = "—" if r["iteration"] is None else f"{r['iteration'] + 1}/{r['total_iterations']}"
        out.append(
            f"| {r['family']} | `{r['task_id']}` | {r['status']} | {it} | "
            f"{fmt(r['mean_reward'], '.2f')} | {fmt(r['episode_length'], '.2f')} | "
            f"{fmt(reward_per_second(r), '.2f')} | "
            + " | ".join(fmt(term(r, t)) for t in CORE) + " |")

    step_names = sorted({k.split("/", 1)[1] for r in rows for k in r["terms"]
                         if k.startswith("Episode_Reward/step_")})
    if step_names:
        out.append("")
        out.append("| 动作族 | " + " | ".join(s.replace("step_", "st_") for s in step_names) + " |")
        out.append("|---|" + "---:|" * len(step_names))
        for r in rows:
            if not any(k.startswith("Episode_Reward/step_") for k in r["terms"]):
                continue
            out.append(f"| {r['family']} | "
                       + " | ".join(fmt(term(r, s)) for s in step_names) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--queue", type=Path, default=QUEUE)
    ap.add_argument("--state", type=Path, default=STATE)
    ap.add_argument("--since", default=None,
                    help="only logs written after this time (ISO, e.g. 2026-12-08T00:00:00)")
    args = ap.parse_args(argv)

    since = datetime.fromisoformat(args.since).timestamp() if args.since else None

    rows = collect(args.queue, args.state, since)
    if not rows:
        print("no training logs yet", file=sys.stderr)
        return 2
    print(markdown(rows))
    print()
    done = sum(1 for r in rows if r["status"] == "done")
    print(f"{len(rows)} log(s) · {done} done · "
          f"{sum(1 for r in rows if r['status'] == 'running')} running")

    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    if args.csv:
        names = sorted({k for r in rows for k in r["terms"]})
        with args.csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["family", "task_id", "status", "iteration", "total_iterations",
                        "mean_reward", "episode_length", "reward_per_second"] + names)
            for r in rows:
                w.writerow([r["family"], r["task_id"], r["status"], r["iteration"],
                            r["total_iterations"], r["mean_reward"], r["episode_length"],
                            reward_per_second(r)]
                           + [r["terms"].get(n) for n in names])
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
