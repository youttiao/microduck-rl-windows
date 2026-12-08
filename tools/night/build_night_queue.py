#!/usr/bin/env python3
"""Build the night training queue from `docs/训练作业清单.md` plus the live code.

The checklist is the source of the job list; the code is the source of the numbers. Every task
id in the doc becomes one job, in the order the doc says to run them ("作业表 A：CMU 动作（28 个，
先做这批)").

    python build_night_queue.py                    # -> D:\\duck\\share\\night_queue.json
    python build_night_queue.py --out other.json
    python build_night_queue.py --print            # just show the order

The doc's tables are parsed, not retyped: both the three marked ones (class C) and the three
plain ones in §2 (classes A/B/S) are picked up by their header row. `class` is derived from the
task id, so a row landing in the wrong table cannot silently change what gets trained.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

DUCK = Path(__file__).resolve().parents[2]
DOC = DUCK / "share" / "microduck-rl-workspace" / "docs" / "训练作业清单.md"
RL = DUCK / "repos" / "microduck_rl"

sys.path.insert(0, str(RL / "scripts"))

# The doc's own order: the CMU batch first, then the rest of the expressive family, then the
# scripted phase motions, then everything that needs no phase fix.
TABLE_ORDER = {"A": 0, "B": 1, "C": 2}


def classify(task_id: str) -> str:
    """The install class, from the task id — the same split the doc's §2 table gives."""
    if task_id.startswith("Mjlab-Expressive-"):
        return "C"
    if re.search(r"GroundGrasp|GroundPick|RollerCrouch|Spin-", task_id):
        return "C"
    if "SitStand" in task_id:
        return "S"
    if re.search(r"Velocity|VelStand|Swizzle", task_id):
        return "B"
    return "A"


def parse_tables(text: str) -> list[dict]:
    """Every job row in the doc, whichever table it is in."""
    rows: list[dict] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line.startswith("|") or "任务 ID" not in line:
            i += 1
            continue
        header = [c.strip() for c in line.strip("|").split("|")]
        if "iters×envs" not in header:
            i += 1
            continue
        i += 2  # header + the |---| separator
        while i < len(lines) and lines[i].strip().startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            i += 1
            if len(cells) != len(header):
                continue
            row = dict(zip(header, cells))
            task_id = row["任务 ID"]
            iters, _, envs = row["iters×envs"].partition("×")
            rows.append({
                "task_id": task_id,
                "class": classify(task_id),
                "envs": int(envs),
                "iters": int(iters),
                "repo": row["仓库名"],
                "duration_s": (float(row["动作时长 T (s)"]) if "动作时长 T (s)" in row
                               else float(row["episode (s)"]) if "episode (s)" in row else None),
                "period_table_s": (float(row["相位周期 = 安装周期 (s)"])
                                   if "相位周期 = 安装周期 (s)" in row else None),
            })
    return rows


def family_of(task_id: str) -> str:
    """The motion a task is a variant of: the twins collapse onto one name."""
    name = task_id.replace("Mjlab-", "").replace("-MicroDuck", "")
    for suffix in ("-Feet", "-R2", "-Scratch", "-Backlash", "-Objects", "-FromPickPitch60",
                   "-FromPick", "-Tall", "-Rough", "-Flat", "-Bold", "-70", "-V3", "-V4",
                   "-Rollers", "-Steps"):
        name = name.replace(suffix, "")
    return name


def variant_rank(task_id: str) -> int:
    """Which variant of a family to try first.

    * `-R2` first: round 2 is the corrected reference, trained from scratch because every
      warm-started round-1 run "dived the neck" (see expressive_motions.py's R2 notes). The
      round-1 twins are superseded, not merely different.
    * then the plain task, then the twins that add something: `-Feet` (footstep targets),
      `-Backlash` (the gear-backlash model the deployed policies use), `-Scratch` (a
      from-scratch hedge).
    """
    if task_id.endswith("-R2-MicroDuck"):
        return 0
    if "Scratch" in task_id:
        return 4
    if "Backlash" in task_id:
        return 3
    if task_id.endswith("-Feet-MicroDuck"):
        return 2
    return 1


def interleave(jobs: list[dict], seed: int | None) -> list[dict]:
    """Round-robin over motion families: one variant of every family, then the second, ...

    A night then yields a cross-section of the whole library instead of eleven slices of one
    corner, and the family order is shuffled so a stopped night is not biased to the same
    families every time. Within a family the variants come in `variant_rank` order.
    """
    import random

    families: dict[str, list[dict]] = {}
    for job in jobs:
        families.setdefault(job["family"], []).append(job)
    for variants in families.values():
        variants.sort(key=lambda j: (variant_rank(j["task_id"]), j["task_id"]))

    order = sorted(families)
    if seed is not None:
        random.Random(seed).shuffle(order)

    out: list[dict] = []
    round_index = 0
    while len(out) < len(jobs):
        for family in order:
            if round_index < len(families[family]):
                job = dict(families[family][round_index])
                job["round"] = round_index + 1
                out.append(job)
        round_index += 1
    return out


def table_key(row: dict) -> int:
    """Sort key: the marked C tables in the doc's order, then the §2 families."""
    if row["class"] != "C":
        return 3
    # The marked tables are the ones whose ids are expressive/CMU; recover which one by content.
    if row["task_id"].startswith("Mjlab-Expressive-Cmu"):
        return TABLE_ORDER["A"]
    if row["task_id"].startswith("Mjlab-Expressive-"):
        return TABLE_ORDER["B"]
    return TABLE_ORDER["C"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DUCK / "share" / "night_queue.json")
    parser.add_argument("--print", action="store_true", help="only print the queue")
    parser.add_argument("--survey", action="store_true",
                        help="only the first variant of every motion family (38 jobs, not 91)")
    parser.add_argument("--seed", type=int, default=None,
                        help="shuffle the family order (default: the doc's order)")
    args = parser.parse_args(argv)

    import phase_recipe as pr

    rows = parse_tables(DOC.read_text(encoding="utf-8"))
    seen: set[str] = set()
    jobs: list[dict] = []
    for row in sorted(rows, key=lambda r: (table_key(r), r["task_id"])):
        if row["task_id"] in seen:
            continue
        seen.add(row["task_id"])
        recipe = pr.recipe_for_task(row["task_id"])
        jobs.append({
            "task_id": row["task_id"],
            "family": family_of(row["task_id"]),
            "class": row["class"],
            "envs": row["envs"],
            "iters": row["iters"],
            "repo": row["repo"],
            "duration_s": row["duration_s"],
            # What the publisher will write into command.period_s, and what the user must put in
            # robotd.toml. None for the scripted class-C motions (their period is in the env cfg)
            # and for the families that are not phase-driven at all.
            "period_s": None if recipe is None else round(recipe.period_s, 6),
            "period_table_s": row["period_table_s"],
        })

    jobs = interleave(jobs, args.seed)
    if args.survey:
        jobs = [job for job in jobs if job["round"] == 1]

    for order, job in enumerate(jobs, 1):
        job["order"] = order

    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "source": str(DOC),
        "mode": "survey" if args.survey else "all",
        "seed": args.seed,
        "count": len(jobs),
        "families": len({job["family"] for job in jobs}),
        "jobs": jobs,
    }

    if args.print:
        for job in jobs:
            print(f"{job['order']:>3} r{job['round']} [{job['class']}] {job['task_id']:<52} "
                  f"{job['iters']}×{job['envs']}  period={job['period_s']}")
    else:
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.out} — {len(jobs)} jobs")

    by_class: dict[str, int] = {}
    for job in jobs:
        by_class[job["class"]] = by_class.get(job["class"], 0) + 1
    print(f"by class: " + ", ".join(f"{k}={v}" for k, v in sorted(by_class.items()))
          + f" · families: {payload['families']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
