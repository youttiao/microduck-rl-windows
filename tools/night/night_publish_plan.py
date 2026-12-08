#!/usr/bin/env python3
"""Build the publish plan for tonight's HD-1910 policies.

The site pairs a policy's two servo versions by "same author + same name once
the servo suffix is stripped", so an HD-1910 repo has to be named exactly
`<published XL330 repo>-hd1910`. The canonical XL330 names live in
`docs/训练作业清单.md` (three tables with different columns: the CMU motions
carry the motion length AND the phase period, the scripted phase family carries
the period, the A/B/S family carries the episode length).

This script reads that document, cross-checks the queue's `repo` fields against
it, and writes one row per family: the XL330 repo, the HD-1910 repo, the policy
name a client would type, the install class, the phase period to put in
`robotd.toml`, and — once the job is done — the ONNX path and the publish
command.

    python D:\\duck\\share\\tools\\night_publish_plan.py
    python D:\\duck\\share\\tools\\night_publish_plan.py --json out.json

Two names come from the Hub rather than the checklist, because they were
grafted after that document was written:

* flamingo: `microduck-flamingo-cycle-hard` -> `microduck-flamingo-cycle-hard-hd1910`
  (the XL330 one is published; the site reads the pairing off the Hub manifest).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import night_snapshot  # noqa: E402  (same directory)

DUCK = Path("D:/duck")
DOC = DUCK / "share" / "microduck-rl-workspace" / "docs" / "训练作业清单.md"
QUEUE = DUCK / "share" / "night_queue_hd1910.json"
STATE = DUCK / "share" / "night_state_hd1910.json"
POINTER = DUCK / "share" / "night_active_queue.json"
VIDEODIR = DUCK / "logs" / "night" / "video"
PUBLISH = "scripts/publish_from_run.py"

#: A repo that carries a version tag on top of the servo suffix:
#: `microduck-flamingo-cycle-hd1910-v2` is the second run of the HD-1910
#: flamingo, and it lives BESIDE v1 instead of overwriting it. The site knows
#: this shape (see `app/policy.py`: a version tag only counts when the servo is
#: in the name too), so the plan has to keep the queue's repo as it is instead
#: of forcing it back to `<xl330 repo>-hd1910`.
VERSION_REPO_RE = re.compile(r"^(?P<base>.+-hd1910)-v(?P<number>\d+)$")

# Families that are not in the checklist: their XL330 repo is read off the Hub.
# `microduck-flamingo-cycle` is what is actually published — the policy NAME
# inside it is "flamingo-cycle-hard", but the REPO is not "...-hard". Verified
# against the Hub API on 12-08 (the "-hard" repo name does not exist).
HUB_REPOS = {
    "Mjlab-FlamingoCycleHard-Flat-MicroDuck": "microduck-flamingo-cycle",
    "Mjlab-FlamingoCycle-Flat-MicroDuck": "microduck-flamingo-cycle",
    "Mjlab-FlamingoCycleGentle-Flat-MicroDuck": "microduck-flamingo-cycle-gentle",
    "Mjlab-SideRoll-Flat-MicroDuck": "microduck-side-roll",
    "Mjlab-Moonwalk-Flat-MicroDuck": "microduck-moonwalk",
}

# The policy NAME is what a client asks for (`robotctl robot do <name>`), and it
# is not always the repo stem: the published XL330 flamingo lives in the repo
# `microduck-flamingo-cycle` but is called `flamingo-cycle-hard`. The HD-1910
# twin keeps that name and adds the servo suffix, so the site's family linking
# — which strips the suffix off the name AND off the task id — connects the two
# on both keys instead of only the task id.
NAME_OVERRIDES = {
    "microduck-flamingo-cycle-hd1910": "flamingo-cycle-hard-hd1910",
}

#: Families that train the WHEELED duck, not the standard-foot one. Their env
#: cfg derives from `make_microduck_velocity_rollers_env_cfg` (RollerStandUp,
#: RollerSlope, VelocitySwizzle) or uses `MICRODUCK_WALK_ROLLERS_ROBOT_CFG`
#: (RollerCrouch) — a different body that needs newly printed parts. The HD-1910
#: twin of such a task is therefore not something to publish; the weights stay
#: on disk in case that body is ever built.
ROLLERS_TASKS = (
    "Mjlab-RollerStandUp-Flat-MicroDuck",
    "Mjlab-RollerSlope-Flat-MicroDuck",
    "Mjlab-RollerCrouch-Flat-MicroDuck",
    "Mjlab-Velocity-Swizzle-MicroDuck",
    "Mjlab-Velocity-Flat-MicroDuck-Rollers",
)

# How the robot drives the policy, per install class.
TWIST_SEMANTICS = {
    "C": "phase-driven: the daemon feeds the phase and takes the control back at phi=0.7",
    "B": "the live twist from the caller (this is a gait, it replaces the duck's legs)",
    "S": "posture flag: the daemon flips it in the sitstand slot",
    "A": "one-shot skill: the owner triggers it, the twist is zeros",
}

# Class B is not one thing: a gait takes a velocity twist, but the flamingo
# takes a POSTURE command. Its twist is [flag, side, 0] — flag 0 = stand on
# two feet, flag 1 = stand on one foot, side = +1 right foot down / -1 left
# foot down — which is exactly what the published XL330 manifest documents.
TWIST_SEMANTICS_OVERRIDE = {
    "Mjlab-FlamingoCycleHard-Flat-MicroDuck": (
        "posture command: twist = [flag, side, 0]; flag = 0 stands on two feet, "
        "flag = 1 stands on one foot, side = +1 keeps the right foot down and "
        "-1 keeps the left one down; the twist is NOT a velocity"
    ),
    "Mjlab-FlamingoCycle-Flat-MicroDuck": (
        "posture command: twist = [flag, side, 0]; flag = 0 stands on two feet, "
        "flag = 1 stands on one foot, side = +1 keeps the right foot down and "
        "-1 keeps the left one down; the twist is NOT a velocity"
    ),
}


def parse_doc() -> dict[str, dict]:
    """task id -> {repo, phase_period_s, motion_s, episode_s} from the checklist.

    The three tables have different columns, so the COLUMN NAMES are read from
    the header row above each table rather than guessed from the cell count:
    "动作时长 T (s)" is the motion length, "相位周期 = 安装周期 (s)" is the period
    that goes into `robotd.toml`, "episode (s)" is how long a one-shot runs.
    """
    doc = DOC.read_text(encoding="utf-8")
    out: dict[str, dict] = {}
    columns: list[str] = []

    for line in doc.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and "任务 ID" in stripped:
            columns = [c.strip() for c in stripped.strip("|").split("|")]
            continue
        m = re.match(r"^\|\s*\d+\s*\|\s*(Mjlab-[^|]+?)\s*\|(.+)\|\s*$", stripped)
        if not m or not columns:
            continue
        task = m.group(1).strip()
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) != len(columns) - 2:   # task id + the columns + the repo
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


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def active_queue() -> tuple[Path, Path]:
    """The queue and the state file of the night that is running (or coming).

    The pointer is what the handover writes at 09:10, so following it keeps the
    plan in step with the night: hard-coding tonight's queue made the plan
    describe a night that had already run, and made it miss the next night's
    flamingo v2 job entirely.
    """
    queue, state = QUEUE, STATE
    pointer = load(POINTER)
    if pointer.get("queue"):
        queue = Path(pointer["queue"])
    if pointer.get("state"):
        state = Path(pointer["state"])
    return queue, state


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    docmap = parse_doc()
    queue_path, state_path = active_queue()
    queue = load(queue_path).get("jobs", [])
    state_jobs = load(state_path).get("jobs", {})
    snapshot = night_snapshot.build(queue_path, state_path)

    rows = []
    mismatches = []
    versioned = []
    seen_tasks: set[str] = set()

    def row_for(job: dict, rec: dict, st: dict) -> dict | None:
        """One publishable row, or None when there is nothing to publish."""
        task = job["task_id"]
        base = job.get("base_task_id", task)
        if base in ROLLERS_TASKS:
            # The wheeled duck: not the body we publish for.
            return None
        info = docmap.get(base, {})
        xl330_repo = info.get("repo") or HUB_REPOS.get(base)
        if not xl330_repo:
            mismatches.append((base, "no XL330 repo in the checklist or the Hub map"))
            return None
        want = xl330_repo + "-hd1910"
        # The queue's repo is what the publisher will use, so it is what the plan
        # has to print — but a repo that only differs by a version tag is a
        # deliberate second version, not a mismatch.
        repo = job.get("repo") or want
        version = ""
        vm = VERSION_REPO_RE.match(repo)
        if vm and vm.group("base") == want:
            version = f"-v{vm.group('number')}"
            versioned.append((task, repo))
        elif repo != want:
            mismatches.append((base, f"queue repo {repo} != {want}"))

        preview = VIDEODIR / f"{task}.mp4"
        name = NAME_OVERRIDES.get(want, want.replace("microduck-", "", 1)) + version

        # A job that carries `needs_state_reset` is trained again from zero, so
        # the record on disk belongs to the PREVIOUS attempt: those weights are
        # not this job's weights, and publishing them under this job's repo and
        # name would put the old policy into the new repo. The state record
        # knows which attempt it is — it carries the repo and the round of the
        # job that produced it.
        stale = False
        if job.get("needs_state_reset") and st:
            rec_repo = st.get("repo") or ""
            rec_round = st.get("round")
            if (rec_repo and rec_repo != repo) or (rec_round is not None and rec_round != job.get("round")):
                stale = True

        row = {
            "task_id": task,
            "family": job.get("family"),
            "class": job.get("class"),
            "status": "待重训" if stale else rec.get("status", "not started"),
            "needs_retrain": bool(job.get("needs_state_reset")),
            "stale_attempt": stale,
            "iters": job.get("iters"),
            "envs": job.get("envs"),
            "xl330_repo": xl330_repo,
            "hd1910_repo": f"youttiao/{repo}",
            "name": name,
            "version": version.lstrip("-") or None,
            "servo": "hd1910",
            "phase_period_s": info.get("phase_period_s"),
            "motion_s": info.get("motion_s"),
            "episode_s": info.get("episode_s"),
            "twist_semantics": TWIST_SEMANTICS_OVERRIDE.get(
                base, TWIST_SEMANTICS.get(job.get("class"), "")),
            "onnx": rec.get("onnx"),
            "run_dir": rec.get("run_dir"),
            "preview": str(preview) if preview.is_file() else None,
            "log": rec.get("log"),
        }
        if stale:
            # The weights on disk are the previous attempt's: keep the paths as
            # a record, but there is nothing to publish under this repo yet.
            row["previous_onnx"] = row.pop("onnx")
            row["previous_run_dir"] = row.pop("run_dir")
        if rec.get("run_dir") and not stale:
            cmd = [f"python {PUBLISH}", str(rec["run_dir"]),
                   "--repo", row["hd1910_repo"], "--task", task, "--name", name]
            if job.get("class") == "C":
                # A phase policy's canonical preview is the one the DAEMON's rules
                # produce, so the publisher renders it. `--preview` and
                # `--render-preview` are two different clips and the publisher
                # refuses both at once.
                cmd += ["--render-preview"]
            elif row["preview"]:
                cmd += ["--preview", row["preview"]]
            row["publish_command"] = " ".join(cmd)
        return row

    for job in queue:
        task = job["task_id"]
        seen_tasks.add(task)
        row = row_for(job, snapshot.get(task, {}), state_jobs.get(task, {}))
        if row is not None:
            rows.append(row)

    # The queue is the night that is running, but a policy trained on a PREVIOUS
    # night is still a policy that has to be published — the queue only decides
    # what runs next, not what exists. Every finished HD-1910 job in the state
    # file that the queue does not mention gets a row too, so the publisher sees
    # the whole set of weights that are ready.
    for task, st in sorted(state_jobs.items()):
        if task in seen_tasks:
            continue
        if not task.endswith("-HD1910"):
            # The XL330 twins live in their own repos; publishing an HD-1910
            # policy into them would replace the XL330 weights.
            continue
        if st.get("status") != "done" or not st.get("onnx"):
            continue
        base = st.get("base_task_id") or task.removesuffix("-HD1910")
        job = {
            "task_id": task,
            "base_task_id": base,
            "family": st.get("family"),
            "class": st.get("class"),
            "iters": st.get("iters"),
            "envs": st.get("envs"),
            "repo": st.get("repo"),
        }
        row = row_for(job, {"status": "done", "onnx": st.get("onnx"),
                             "run_dir": st.get("run_dir"), "log": st.get("log")}, st)
        if row is not None:
            row["from_previous_night"] = True
            rows.append(row)

    rows.sort(key=lambda r: (str(r["class"]), str(r["family"])))

    if mismatches:
        print("仓库名对不上清单的地方（需要人工确认）：")
        for base, why in mismatches:
            print(f"  {base}: {why}")
        print()

    if versioned:
        print("版本号仓库（与旧版并存，不覆盖）：")
        for task, repo in versioned:
            print(f"  {task}: youttiao/{repo}")
        print()

    done = [r for r in rows if r["status"] == "done"]
    print(f"{len(rows)} 个族 · 已训完 {len(done)} · 队列 {len(queue)} 个 job\n")
    print("| class | 动作族 | XL330 仓库 | HD-1910 仓库 | 名字 | 周期(s) | 状态 | ONNX |")
    print("|---|---|---|---|---|---:|---|---|")
    for r in rows:
        period = "—" if r["phase_period_s"] is None else f"{r['phase_period_s']:.6f}"
        onnx = "有" if r.get("onnx") else "—"
        print(f"| {r['class']} | {r['family']} | {r['xl330_repo']} | {r['hd1910_repo']} | "
              f"`{r['name']}` | {period} | {r['status']} | {onnx} |")

    print()
    for r in rows:
        if r.get("publish_command"):
            print(f"{r['task_id']}\n  {r['publish_command']}\n")

    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
