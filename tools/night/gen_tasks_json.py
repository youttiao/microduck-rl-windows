#!/usr/bin/env python3
"""Produce TASKS.json from the LIVE env configs on this machine.

`tools/introspect_tasks.py` (which normally writes TASKS.json) lives in the workspace above the
Mac's checkout and is not here, so `gen_job_tables.py --check` and `phase_recipe.py --all` could
not run. This reads the same numbers out of the registry instead:

    python D:\\duck\\share\\tools\\gen_tasks_json.py

Two consumers, two paths — that is why it writes twice:

* `gen_job_tables.py` defaults `--tasks` to `<workspace>/../TASKS.json` = `D:\\duck\\share\\TASKS.json`.
* `phase_recipe.py` looks for `TASKS.json` beside the repo or inside it = `D:\\duck\\repos\\TASKS.json`.

Field notes:

* `manifest_duration_s` / `motion_period_s` / `ground_pick_period_s` all come from the env cfg:
  `episode_length_s` and `commands["twist"].period`.
* `ground_pick_period_s` is rounded to THREE decimals, because that is what the tables in
  `docs/训练作业清单.md` show (they pad it back out to six). The exact value stays inside
  `phase_recipe.cross_check`'s 5e-4 tolerance for every task here.
* `train_iters` / `train_envs` are the checklist's planned budget, NOT `rl_cfg.max_iterations`
  (the registry's own numbers are 7000 / 3000 / 20000 and are not what the 5080 runs).

Scope — which tasks end up in the file:

* `--servo` picks the actuator: `xl330` (default), `hd1910` or `both`. The HD-1910 tasks are
  the same families with the Feetech actuator (`<task_id>-HD1910`), so they carry the same
  class, budget and periods.
* `--include-extra` adds the families that exist in the registry but are NOT in
  `docs/训练作业清单.md` (moonwalk, flamingo, side-roll — all grafted after that document was
  written). They are off by default so the checklist's own tables keep matching the file
  the Mac-side tools read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.tasks.registry import list_tasks, load_env_cfg

DUCK = Path("D:/duck")
OUT_SHARE = DUCK / "share" / "TASKS.json"
OUT_REPOS = DUCK / "repos" / "TASKS.json"

# The checklist's planned budget. B (gait) gets 4x the iterations; everything else 1000x4096.
TRAIN_ENVS = 4096
TRAIN_ITERS = {"B": 4000}
DEFAULT_ITERS = 1000

# Scripted class-C families: the motion is phase segments written in the env cfg, not a CSV.
SCRIPTED_C = ("GroundGrasp", "GroundPick", "RollerCrouch", "Spin")
CLASS_A = ("BallKick", "RollerSlope", "RollerStandUp", "Roulade", "StandUp")
CLASS_B = ("VelStand", "Velocity")
CLASS_S = ("SitStand",)

# Families grafted after the checklist was written: real tasks, but not in its tables.
# `--include-extra` puts them in the file.
EXTRA_C = ("Moonwalk", "FlamingoCycle", "SideRoll")

HD1910_SUFFIX = "-HD1910"


def classify(task_id: str, include_extra: bool = False) -> str | None:
    """The install class the checklist gives a task, or None for a task that is not ours."""
    if "MicroDuck" not in task_id:
        return None  # mjlab's own examples: Cartpole, Unitree, Yam
    name = task_id.removeprefix("Mjlab-")
    if name.startswith("Expressive-"):
        return "C"
    for family in SCRIPTED_C:
        if name.startswith(family + "-"):
            return "C"
    for family in CLASS_A:
        if name.startswith(family + "-"):
            return "A"
    for family in CLASS_B:
        if name.startswith(family + "-"):
            return "B"
    for family in CLASS_S:
        if name.startswith(family + "-"):
            return "S"
    for family in EXTRA_C:
        if name.startswith(family):
            if include_extra:
                return "C"
            return None
    raise SystemExit(f"error: no class for {task_id} — add its family to classify()")


def servo_of(task_id: str) -> str:
    return "hd1910" if task_id.endswith(HD1910_SUFFIX) else "xl330"


def build(servo: str = "xl330", include_extra: bool = False) -> tuple[list[dict], list[str]]:
    tasks: list[dict] = []
    skipped: list[str] = []
    for task_id in sorted(list_tasks()):
        if servo != "both" and servo_of(task_id) != servo:
            skipped.append(task_id)
            continue
        cls = classify(task_id, include_extra=include_extra)
        if cls is None:
            skipped.append(task_id)
            continue
        cfg = load_env_cfg(task_id, play=False)
        twist = cfg.commands.get("twist") if hasattr(cfg.commands, "get") else None
        period = getattr(twist, "period", None) if twist is not None else None
        tasks.append({
            "task_id": task_id,
            "class": cls,
            "train_iters": TRAIN_ITERS.get(cls, DEFAULT_ITERS),
            "train_envs": TRAIN_ENVS,
            "manifest_duration_s": round(float(cfg.episode_length_s), 6),
            # Rounded to 3 decimals: that is what the doc's tables carry (padded back to 6).
            "ground_pick_period_s": None if period is None else round(float(period), 3),
            "motion_period_s": None if period is None else round(float(period), 6),
        })
    return tasks, skipped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, action="append", default=None,
                    help="where to write (default: both consumers' paths)")
    ap.add_argument("--servo", choices=("xl330", "hd1910", "both"), default="xl330",
                    help="which actuator's tasks to write (default: xl330, as the checklist lists)")
    ap.add_argument("--include-extra", action="store_true",
                    help="also write the families that are not in the checklist's tables")
    args = ap.parse_args(argv)

    tasks, skipped = build(servo=args.servo, include_extra=args.include_extra)
    payload = {
        "generated_by": "D:/duck/share/tools/gen_tasks_json.py",
        "source": "live env configs via mjlab.tasks.registry",
        "servo": args.servo,
        "tasks": tasks,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    for out in (args.out or [OUT_SHARE, OUT_REPOS]):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out} ({len(tasks)} tasks)")

    by_class: dict[str, int] = {}
    for t in tasks:
        by_class[t["class"]] = by_class.get(t["class"], 0) + 1
    print("classes:", ", ".join(f"{k}={v}" for k, v in sorted(by_class.items())))
    print(f"skipped {len(skipped)} tasks (other servo / not ours)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
