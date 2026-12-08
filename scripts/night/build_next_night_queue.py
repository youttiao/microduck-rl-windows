#!/usr/bin/env python3
"""Build the next night's HD-1910 queue.

Tonight's queue (39 jobs) cannot finish: the card fits two 4096-env jobs and
the night is eight hours long.  What is left over is worth having ready, and
the order matters more than the content:

* **first** the families whose XL330 version is ALREADY on the Hub — those are
  the ones the site can show as two servo versions of the same policy, which
  is what the user asked for;
* **then** the `-Rough` families — the same duck on rough ground, so no new
  plastic is needed;
* **then** everything else that exists as an HD-1910 twin and needs no new
  parts.

Skipped on purpose: the `-Feet-` bodies (a different duck: they need newly
printed parts), the `-Backlash-` ids (no Feetech+backlash actuator exists) and
the grasp-object variants (they need new objects).

    python build_next_night_queue.py            # write the queue
    python build_next_night_queue.py --dry-run  # only print it
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

DUCK = Path("D:/duck")
TASKS = DUCK / "share" / "TASKS_hd1910.json"
DOC = DUCK / "share" / "microduck-rl-workspace" / "docs" / "训练作业清单.md"
TONIGHT_QUEUE = DUCK / "share" / "night_queue_hd1910.json"
TONIGHT_STATE = DUCK / "share" / "night_state_hd1910.json"
OUT = DUCK / "share" / "night_queue_hd1910_next.json"
HUB_API = "https://huggingface.co/api/models?author=youttiao&limit=200"

#: Families that need something that does not exist yet.
#:
#: The rollers tasks are the WHEELED duck, not the footed one the user has:
#:   * `RollerStandUp`, `RollerSlope` — `cfg = make_microduck_velocity_rollers_env_cfg(...)`
#:   * `RollerCrouch` — `cfg.scene.entities = {"robot": MICRODUCK_WALK_ROLLERS_ROBOT_CFG}`
#:   * `Velocity-Flat-MicroDuck-Rollers` — the stride env
#:   * `Velocity-Swizzle` — `make_microduck_velocity_swizzle_env_cfg` reuses the
#:     stride env wholesale (robot, obs, command, DR), so it is the same chassis
#:     even though its name does not say "Roller".
#: A different body means newly printed parts, and the user asked for the
#: official parts only.
SKIP_REASONS = [
    ("-Feet-", "另一只鸭子（Feet 机身）—— 需要新打印件"),
    ("-Backlash-", "backlash 编码器 —— 没有 Feetech+backlash 执行器"),
    ("GroundGrasp", "抓取任务 —— 需要新的抓取物件"),
    ("Roller", "轮式底盘（RollerStandUp / RollerSlope / RollerCrouch / Velocity-Rollers）"
               "—— 不是官方物件，要新打印件"),
    ("Swizzle", "轮式底盘（Velocity-Swizzle 复用 rollers 机身）"
                "—— 不是官方物件，要新打印件"),
]

#: Families the checklist does not list, with the repo the Hub actually has.
#: The published XL330 flamingo lives in `microduck-flamingo-cycle` under the
#: name `flamingo-cycle-hard`, so the gentle variant is the only other one
#: that gets its own repo.
HUB_REPOS = {
    "Mjlab-FlamingoCycleHard-Flat-MicroDuck": "microduck-flamingo-cycle",
    "Mjlab-FlamingoCycleGentle-Flat-MicroDuck": "microduck-flamingo-cycle-gentle",
    "Mjlab-Moonwalk-Flat-MicroDuck": "microduck-moonwalk",
    "Mjlab-SideRoll-Flat-MicroDuck": "microduck-side-roll",
}

#: `FlamingoCycle` and `FlamingoCycleHard` share the XL330 repo, so they would
#: share the HD-1910 one too — and a repo carries exactly one policy.onnx.
REPO_COLLISIONS = {"Mjlab-FlamingoCycle-Flat-MicroDuck": "microduck-flamingo-cycle"}

#: The family that is trained a second time, with the ramp reward.
FLAMINGO_TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"


def parse_doc() -> dict[str, dict]:
    """XL330 task id -> {repo, phase_period_s, motion_s, episode_s} from the checklist."""
    out: dict[str, dict] = {}
    columns: list[str] = []
    for line in DOC.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and "任务 ID" in stripped:
            columns = [c.strip() for c in stripped.strip("|").split("|")]
            continue
        m = re.match(r"^\|\s*\d+\s*\|\s*(Mjlab-[^|]+?)\s*\|(.+)\|\s*$", stripped)
        if not m or not columns:
            continue
        task = m.group(1).strip()
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) != len(columns) - 2:
            continue
        entry: dict = {}
        for name, cell in zip(columns[2:], cells):
            if name == "仓库名":
                entry["repo"] = cell.strip("`")
            elif "相位周期" in name:
                entry["phase_period_s"] = float(cell)
            elif "动作时长" in name:
                entry["motion_s"] = float(cell)
            elif "episode" in name:
                entry["episode_s"] = float(cell)
        if "repo" in entry:
            out[task] = entry
    return out


def hub_repos() -> set[str]:
    req = urllib.request.Request(HUB_API, headers={"User-Agent": "microduck-night"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return {r.get("id", "") for r in payload}


def family_of(task_id: str) -> str:
    """`Mjlab-GroundPick-Rough-MicroDuck-HD1910` -> `GroundPick-Rough`."""
    name = task_id.removeprefix("Mjlab-")
    for suffix in ("-MicroDuck-HD1910", "-MicroDuck-Rollers-HD1910"):
        name = name.removesuffix(suffix)
    return name.removesuffix("-Flat")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-flamingo-retrain", dest="flamingo_retrain", action="store_false",
                    help="do not put the flamingo re-train (ramp reward) first")
    args = ap.parse_args()

    task_table = json.loads(TASKS.read_text(encoding="utf-8"))["tasks"]
    docmap = parse_doc()
    tonight = json.loads(TONIGHT_QUEUE.read_text(encoding="utf-8"))["jobs"]
    state = json.loads(TONIGHT_STATE.read_text(encoding="utf-8")).get("jobs", {})
    published = hub_repos()

    done = {t for t, rec in state.items() if rec.get("status") == "done"}
    tonight_ids = {job["task_id"] for job in tonight}
    tonight_by_id = {job["task_id"]: job for job in tonight}

    pairs: list[dict] = []      # the XL330 version is on the Hub
    rough: list[dict] = []      # rough ground, no new plastic
    others: list[dict] = []     # everything else that needs no new parts
    skipped: list[tuple[str, str]] = []

    for entry in task_table:
        task = entry["task_id"]
        base = task.removesuffix("-HD1910")
        reason = next((why for needle, why in SKIP_REASONS if needle in base), None)
        if reason:
            skipped.append((task, reason))
            continue
        info = docmap.get(base)
        xl330_repo = (info or {}).get("repo") or HUB_REPOS.get(base)
        if not xl330_repo:
            skipped.append((task, "清单里没有这个任务的仓库名"))
            continue
        if REPO_COLLISIONS.get(base) == xl330_repo:
            skipped.append((task, f"与 {xl330_repo}-hd1910 撞仓库名（一个仓库只能放一份策略）"))
            continue
        job = {
            "task_id": task,
            "base_task_id": base,
            "class": entry["class"],
            "iters": entry["train_iters"],
            "envs": entry["train_envs"],
            "family": family_of(task),
            "repo": xl330_repo + "-hd1910",
            "servo": "hd1910",
            "round": 1,
            "duration_s": entry.get("manifest_duration_s"),
            "period_s": entry.get("motion_period_s"),
            "period_table_s": entry.get("ground_pick_period_s"),
            "xl330_repo": xl330_repo,
            "xl330_published": f"youttiao/{xl330_repo}" in published,
            "status_now": state.get(task, {}).get("status", "not started"),
        }
        if job["xl330_published"]:
            pairs.append(job)
        elif "Rough" in base:
            rough.append(job)
        else:
            others.append(job)

    # The ones still pending from tonight come first: their state record knows
    # where they got to, and a job that was in flight can be resumed.
    pending_tonight = []
    for job in tonight:
        if job["task_id"] in done:
            continue
        # The same exclusions apply to what is left over from tonight: a job
        # that was in the queue does not make it a family we are allowed to
        # train (the rollers tasks were in tonight's queue by accident).
        base0 = (job.get("base_task_id") or job["task_id"].removesuffix("-HD1910"))
        reason0 = next((why for needle, why in SKIP_REASONS if needle in base0), None)
        if reason0:
            skipped.append((job["task_id"], reason0))
            continue
        entry = dict(job)
        base = entry.get("base_task_id") or entry["task_id"].removesuffix("-HD1910")
        xl330_repo = (docmap.get(base) or {}).get("repo") or HUB_REPOS.get(base) or ""
        entry["xl330_repo"] = xl330_repo
        entry["xl330_published"] = bool(xl330_repo) and f"youttiao/{xl330_repo}" in published
        entry["status_now"] = state.get(entry["task_id"], {}).get("status", "not started")
        pending_tonight.append(entry)
    pending_tonight.sort(key=lambda j: (not j.get("xl330_published"), j.get("order", 0)))

    fresh = [j for j in pairs + rough + others if j["task_id"] not in tonight_ids]

    # The order is the point: the families whose XL330 version is already on the
    # Hub come first (they are the ones the site can show as two servo
    # versions), then the rough-ground families (same duck, no new plastic),
    # then everything else.
    def tier(job: dict) -> tuple[int, int]:
        if job.get("xl330_published"):
            return (0, job.get("order", 0))
        if "Rough" in job["task_id"]:
            return (1, job.get("order", 0))
        return (2, job.get("order", 0))

    jobs: list[dict] = []
    for order, job in enumerate(sorted(pending_tonight + fresh, key=tier), start=1):
        job["order"] = order
        jobs.append(job)

    # The flamingo is trained again from scratch with the ramp reward: tonight's
    # run still used the old gaussian, so the left/right asymmetry is still there.
    # The queue skips a job the state says is `done`, so this one has to go in
    # by hand -- and the state record has to be cleared before the night starts
    # (python D:\duck\runs\reset_queue_state.py Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910),
    # or the queue would skip it silently.
    if args.flamingo_retrain:
        pinned = None
        # Tonight's own entry is the right one: it carries the 4500 iterations
        # and the class B (perpetual) install class of this family. The task
        # table only knows the generic entry.
        for job in tonight:
            if job["task_id"] == FLAMINGO_TASK:
                pinned = dict(job)
                break
        if pinned is None:
            entry = next((e for e in task_table if e["task_id"] == FLAMINGO_TASK), None)
            if entry is not None:
                base = FLAMINGO_TASK.removesuffix("-HD1910")
                pinned = {
                    "task_id": FLAMINGO_TASK,
                    "base_task_id": base,
                    "class": entry["class"],
                    "iters": entry["train_iters"],
                    "envs": entry["train_envs"],
                    "family": family_of(FLAMINGO_TASK),
                    "repo": (docmap.get(base) or {}).get("repo", "microduck-flamingo-cycle") + "-hd1910",
                    "servo": "hd1910",
                    "round": 2,
                    "xl330_repo": (docmap.get(base) or {}).get("repo", "microduck-flamingo-cycle"),
                    "xl330_published": True,
                    "status_now": state.get(FLAMINGO_TASK, {}).get("status", "not started"),
                }
        if pinned is not None:
            pinned["round"] = 2
            pinned["needs_state_reset"] = True
            pinned["note"] = ("retrain from scratch with the ramp reward "
                              "(fl_swing_foot_clear shape=ramp, min_clearance=0.06); "
                              "clear the state record first or the queue skips it")
            jobs = [pinned] + jobs
            for order, job in enumerate(jobs, start=1):
                job["order"] = order

    doc = {
        "generated": "2026-12-08 night 2",
        "source": "TASKS_hd1910.json + 训练作业清单.md + the Hub",
        "mode": "survey-hd1910-next",
        "servo": "hd1910",
        "count": len(jobs),
        "head": jobs[0]["task_id"] if jobs else None,
        "jobs": jobs,
    }
    print(f"{len(jobs)} jobs for the next night")
    print(f"  {len(pending_tonight)} pending from tonight · {len(fresh)} new\n")
    for job in jobs:
        mark = "PAIR" if job.get("xl330_published") else ("ROUGH" if "Rough" in job["task_id"] else "new ")
        print(f"  {job['order']:>3} {mark} [{job['class']}] {job['task_id']:<56} "
              f"{job['iters']}x{job['envs']}  now={job.get('status_now')}")
    print(f"\nskipped {len(skipped)}:")
    seen: set[str] = set()
    for task, why in skipped:
        if why in seen:
            continue
        seen.add(why)
        print(f"  {why}")

    if not args.dry_run:
        OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwritten: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
