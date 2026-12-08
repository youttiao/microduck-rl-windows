#!/usr/bin/env python3
"""Tonight's two newly grafted policies: the reward table.

`night_report.py` reads the old queue's logs (`*_<task_id>.log`). Tonight's runs came
through `night_new_policies.py` and are named `<stamp>_new_<Family>.log`, so this reads
those instead and reports the same thing: the last completed learning iteration of
each run, the mean reward, and every tracked reward term.

    python D:\\duck\\share\\tools\\new_policy_report.py
    python D:\\duck\\share\\tools\\new_policy_report.py --json out.json

A run that is still training is reported at its last finished iteration, so this is
safe to run mid-run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DUCK = Path("D:/duck")
LOGDIR = DUCK / "logs" / "night"
STATE = DUCK / "share" / "night_state_new.json"

ITER = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
SCALAR = re.compile(r"^\s*Mean (reward|episode length|action std):\s+(-?[\d.]+)")
TERM = re.compile(r"^\s*(Episode_Reward|Episode_Metrics|Curriculum)/([A-Za-z0-9_]+):\s+(-?[\d.]+)\s*$")
LOG_NAME = re.compile(r"^\d{8}-\d{4}_new_(.+)\.log$")

#: The env runs at 50 Hz, so episode_length (steps) / 50 is the episode's wall clock.
STEP_HZ = 50.0

#: The families tonight's queue was about, in the order they were planned.
FAMILY_ORDER = ["FlamingoCycleHard", "SideRoll"]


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
            # A new block starts: keep only what the previous one had collected.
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


def envs_of(path: Path) -> int | None:
    """The env count the run actually used, from the command line in the log header.

    The state file records the planned count; an `--envs` override changes it, and the
    log header is the only place that shows what really ran.
    """
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            header = handle.readline()
    except OSError:
        return None
    m = re.search(r"--env\.scene\.num-envs\s+(\d+)", header)
    return int(m.group(1)) if m else None


def collect() -> list[dict]:
    state = {}
    try:
        state = json.loads(STATE.read_text(encoding="utf-8")).get("jobs", {})
    except (OSError, ValueError):
        state = {}

    # The state file is keyed by task_id; each record names the family and the log
    # of the run that is actually in flight. A family may have several logs on disk
    # from the restarts tonight -- only the live one counts.
    newest_by_family: dict[str, Path] = {}
    for path in LOGDIR.glob("*_new_*.log"):
        if path.name.endswith((".smoke.log", ".export.log")):
            continue
        m = LOG_NAME.match(path.name)
        if not m:
            continue
        family = m.group(1)
        best = newest_by_family.get(family)
        if best is None or path.stat().st_mtime > best.stat().st_mtime:
            newest_by_family[family] = path

    rows: list[dict] = []
    for task_id, rec in state.items():
        family = rec.get("family") or task_id
        path = Path(rec["log"]) if rec.get("log") else newest_by_family.get(family)
        parsed = parse_log(path) if path and path.is_file() else None
        rows.append({
            "family": family,
            "task_id": task_id,
            "status": rec.get("status", "running"),
            "minutes": rec.get("minutes"),
            "envs": (envs_of(path) if path and path.is_file() else None) or rec.get("envs"),
            "iters": rec.get("iters"),
            "log": str(path) if path else None,
            "iteration": None if parsed is None else parsed["iteration"],
            "total_iterations": None if parsed is None else parsed["total_iterations"],
            "mean_reward": None if parsed is None else parsed["scalars"].get("reward"),
            "episode_length": None if parsed is None else parsed["scalars"].get("episode length"),
            "terms": {} if parsed is None else parsed["terms"],
        })

    order = {name: i for i, name in enumerate(FAMILY_ORDER)}
    rows.sort(key=lambda r: order.get(r["family"], 99))
    return rows


def reward_per_second(row: dict) -> float | None:
    reward, length = row["mean_reward"], row["episode_length"]
    if reward is None or not length:
        return None
    return reward / (length / STEP_HZ)


def fmt(value, spec: str = ".4f") -> str:
    return "—" if value is None else format(value, spec)


def reward_terms(row: dict) -> dict[str, float]:
    return {k.split("/", 1)[1]: v for k, v in row["terms"].items() if k.startswith("Episode_Reward/")}


def markdown(rows: list[dict]) -> str:
    out = ["| 动作族 | 任务 | 状态 | 迭代 | Mean reward | ep len | reward/s |",
           "|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        it = "—" if r["iteration"] is None else f"{r['iteration'] + 1}/{r['total_iterations']}"
        out.append(
            f"| {r['family']} | `{r['task_id']}` | {r['status']} | {it} | "
            f"{fmt(r['mean_reward'], '.2f')} | {fmt(r['episode_length'], '.2f')} | "
            f"{fmt(reward_per_second(r), '.2f')} |")

    names = sorted({n for r in rows for n in reward_terms(r)})
    if names:
        out.append("")
        out.append("| 动作族 | " + " | ".join(names) + " |")
        out.append("|---|" + "---:|" * len(names))
        for r in rows:
            terms = reward_terms(r)
            out.append(f"| {r['family']} | "
                       + " | ".join(fmt(terms.get(n)) for n in names) + " |")

    # Termination / curriculum / metric terms, each family keeping only the ones it has.
    groups = ("Episode_Termination", "Curriculum", "Episode_Metrics")
    pairs = sorted({k for r in rows for k in r["terms"]
                     if k.split("/", 1)[0] in groups})
    if pairs:
        out.append("")
        out.append("| 动作族 | " + " | ".join(k.split("/", 1)[1] for k in pairs) + " |")
        out.append("|---|" + "---:|" * len(pairs))
        for r in rows:
            out.append(f"| {r['family']} | "
                       + " | ".join(fmt(r["terms"].get(k)) for k in pairs) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    rows = collect()
    if not rows:
        print("no new-policy training logs yet", file=sys.stderr)
        return 2
    print(markdown(rows))
    print()
    for r in rows:
        mins = r.get("minutes") or {}
        total = sum(mins.values()) if isinstance(mins, dict) else 0
        print(f"{r['family']}: {r['status']} · iter {r['iteration']} · "
              f"{total:.1f} min on GPU · envs {r['envs']}")

    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
