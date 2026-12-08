#!/usr/bin/env python3
"""Publish tonight's HD-1910 policies, one family at a time, from the plan.

The queue trains and exports; it deliberately does not publish. This reads
`night_publish_plan.json` — the source of truth for the repo name, the policy
name and the install class — and runs the publisher for every family that has
weights ready.

Three rules the driver keeps:

* **Never `--force`.** A repo carries exactly one `policy.onnx`; a family that
  is already published is skipped, not overwritten. The XL330 flamingo lives in
  `microduck-flamingo-cycle` and is never touched — every HD-1910 family gets
  its own repo with `-hd1910` on the end.
* **The plan decides the shape.** The repo, the policy name and the install
  class come from the plan, and `--install-class` makes the publisher refuse if
  the manifest it built says something else.
* **Nothing is published without a preview.** A class-C policy's canonical
  preview is rendered by the publisher itself; for the others it is the clip
  the queue rendered on CPU. A family whose clip is not there yet is left for
  the next pass rather than published with a hole in it.

    python publish_night_hd1910.py --only Flamingo
    python publish_night_hd1910.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DUCK = Path("D:/duck")
REPO = DUCK / "repos" / "microduck_rl"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
PLAN = DUCK / "share" / "night_publish_plan.json"
RESULTS = DUCK / "share" / "night_publish_results.json"
LOGS = REPO / "logs" / "rsl_rl"
VIDEODIR = DUCK / "logs" / "night" / "video"

#: The flamingo's own description. Every other published policy uses its task
#: id as the description; this one says what the duck is being asked to do,
#: because "stand on one foot" is not something a task id explains.
#:
#: The numbers in it are NOT written by hand: `finish_flamingo.py` measures the
#: final weights and writes them into `flamingo_it4500_measured.json`, together
#: with the description those numbers imply. Publishing without a measurement
#: would put a claim on the Hub that nobody checked, so the static text below is
#: only a fallback for a family that was never measured.
DESCRIPTIONS = {
    "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910": (
        "Stand on one foot on command and come back to a two-foot stand: "
        "twist = [flag, side, 0]. Trained locally against the Feetech HD-1910 servos "
        "(4500 iterations, 4096 envs)."
    ),
}

#: Where `finish_flamingo.py` leaves the measurement of the final weights.
MEASURED = DUCK / "runs" / "flamingo_it4500_measured.json"


def measured_description(task: str, measured_path: Path | None = None) -> str | None:
    """The description the measurement produced for this task, if there is one."""
    path = measured_path or MEASURED
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("task") != task:
        return None
    text = data.get("description")
    return text if isinstance(text, str) and text.strip() else None

CLASS_MAP = {"A": "a", "B": "b", "C": "c", "S": "s"}

#: Families that must never reach the Hub from this pipeline.
#:
#: The rollers tasks (`RollerStandUp`, `RollerCrouch`, `RollerSlope`,
#: `Velocity-...-Rollers`, `Velocity-Swizzle`) all train the WHEELED duck:
#: the first three derive from `make_microduck_velocity_rollers_env_cfg`, the
#: crouch one uses `MICRODUCK_WALK_ROLLERS_ROBOT_CFG`, and the swizzle reuses
#: the stride env wholesale. That is a different body: it needs newly printed
#: parts, and the user asked for the official parts only. Their weights stay on
#: disk. "Swizzle" is in the list because its name does not say "Roller".
SKIP_FAMILIES = ("Roller", "Swizzle")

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


def hub_has_policy(repo_id: str) -> bool | None:
    """Whether the Hub repo already carries a policy.onnx.

    None when the repo does not exist yet — which is the normal case.
    """
    url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        for candidate in (
            Path.home() / ".cache" / "huggingface" / "token",
            Path.home() / ".huggingface" / "token",
        ):
            if candidate.is_file():
                token = candidate.read_text(encoding="utf-8").strip()
                break
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        return None
    except Exception:  # noqa: BLE001 - the network is not the point of this check
        return None
    files = [f.get("rfilename", "") for f in payload.get("siblings", [])]
    return any(f.endswith(".onnx") for f in files)


def experiment_map() -> dict[str, str]:
    """task id -> the `logs/rsl_rl/<experiment_name>` directory it writes to."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""  # the night queue's jobs keep their VRAM
    try:
        done = subprocess.run([str(PYTHON), "-c", EXPERIMENT_MAP], cwd=str(REPO),
                              capture_output=True, text=True, timeout=900, env=env)
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (subprocess.SubprocessError, ValueError, IndexError) as exc:
        print(f"warning: could not read the experiment names ({exc})", file=sys.stderr)
        return {}


def find_run_dir(task_id: str, experiment: str | None, planned: str | None) -> str | None:
    """The run directory to publish: the plan's, else the newest one on disk.

    A run directory qualifies when it has a checkpoint AND an exported ONNX —
    the publisher reads the ONNX (the normalizer is baked into it) and never
    re-exports, so no VRAM is taken from the night queue.
    """
    if planned:
        path = Path(planned)
        if path.is_dir() and list(path.glob("*.onnx")):
            return planned
    if not experiment:
        return None
    root = LOGS / experiment
    if not root.is_dir():
        return None
    best: tuple[float, Path] | None = None
    for run in root.iterdir():
        if not run.is_dir():
            continue
        onnx = sorted(run.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
        if not onnx or not list(run.glob("model_*.pt")):
            continue
        mtime = onnx[-1].stat().st_mtime
        if best is None or mtime > best[0]:
            best = (mtime, run)
    return str(best[1]) if best else None


def preview_for(row: dict) -> str | None:
    """The clip to upload as the canonical preview.

    The plan carries the path it had when the plan was written; the queue
    renders the clips afterwards, so the file is looked up again here rather
    than trusting a snapshot that says "no clip yet".
    """
    planned = row.get("preview")
    if planned and Path(planned).is_file():
        return planned
    candidate = VIDEODIR / f"{row['task_id']}.mp4"
    return str(candidate) if candidate.is_file() else None


def build_command(row: dict, run_dir: str) -> list[str]:
    cmd = [str(PYTHON), "scripts/publish_from_run.py", run_dir,
           "--repo", row["hd1910_repo"], "--task", row["task_id"],
           "--name", row["name"], "--no-private"]
    klass = CLASS_MAP.get(str(row.get("class", "")).upper())
    if klass:
        cmd += ["--install-class", klass]
    if row.get("description"):
        cmd += ["--description", row["description"]]
    if str(row.get("class", "")).upper() == "C":
        cmd += ["--render-preview"]
    else:
        preview = preview_for(row)
        if not preview:
            # A family without a clip is left for the next pass: publishing it
            # now would put a policy on the Hub with no preview and no way to
            # add one later (a repo carries exactly one policy.onnx).
            raise FileNotFoundError(
                f"{row['task_id']}: no preview clip at {VIDEODIR / (row['task_id'] + '.mp4')}"
            )
        cmd += ["--preview", preview]
    return cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--only", default=None, help="only families whose task id contains this")
    ap.add_argument("--measured", type=Path, default=None,
                    help="the measurement json the description comes from "
                         "(default: the first HD-1910 flamingo run's)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not touch a repo that already carries a policy.onnx")
    ap.add_argument("--include-running", action="store_true",
                    help="publish a family whose job has not finished yet (the weights "
                         "on disk are from a checkpoint mid-run, not the final policy)")
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args(argv)

    rows = json.loads(args.plan.read_text(encoding="utf-8"))
    experiments = experiment_map()
    results: list[dict] = []
    published = skipped = failed = 0

    for row in rows:
        task = row["task_id"]
        if args.only and args.only.lower() not in task.lower():
            continue
        repo = row.get("hd1910_repo") or ""
        entry = {"task_id": task, "family": row.get("family"), "repo": repo,
                 "name": row.get("name"), "class": row.get("class"),
                 "status": row.get("status")}

        if not repo:
            entry["status"] = "no repo in the plan"
            results.append(entry)
            continue

        if any(needle in task for needle in SKIP_FAMILIES):
            entry["status"] = "not published on purpose: the wheeled chassis"
            results.append(entry)
            skipped += 1
            print(f"[skip] {row.get('family')}: the rollers chassis -- not the "
                  "official body, its weights stay on disk")
            continue

        # A family is published when the QUEUE says the job finished: a run
        # directory that is still being written into holds the weights of some
        # checkpoint in the middle of the run, not the policy that was trained.
        if not args.include_running and str(row.get("status")) != "done":
            entry["status"] = f"not finished yet ({row.get('status')})"
            results.append(entry)
            skipped += 1
            print(f"[skip] {row.get('family')}: {row.get('status')}")
            continue

        run_dir = find_run_dir(task, experiments.get(task), row.get("run_dir"))
        if not run_dir:
            entry["status"] = "no run directory with weights yet"
            results.append(entry)
            skipped += 1
            print(f"[skip] {row.get('family')}: no run directory with weights yet")
            continue

        if args.skip_existing:
            has = hub_has_policy(repo)
            if has:
                entry["status"] = "already published"
                results.append(entry)
                skipped += 1
                print(f"[skip] {row.get('family')}: {repo} already carries a policy")
                continue

        try:
            description = measured_description(task, args.measured) or DESCRIPTIONS.get(task)
            cmd = build_command({**row, "description": description}, run_dir)
        except FileNotFoundError as exc:
            entry["status"] = str(exc)
            results.append(entry)
            skipped += 1
            print(f"[skip] {row.get('family')}: {exc}")
            continue
        if args.dry_run:
            cmd = cmd + ["--dry-run"]
        entry["command"] = " ".join(cmd)
        entry["run_dir"] = run_dir
        print(f"[publish] {row.get('family')} -> {repo}", flush=True)
        started = time.time()
        done = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        entry["exit"] = done.returncode
        entry["minutes"] = round((time.time() - started) / 60.0, 2)
        entry["log"] = (done.stdout or "") + (done.stderr or "")
        if done.returncode == 0:
            entry["status"] = "published"
            published += 1
            print(f"           ok in {entry['minutes']} min")
        else:
            entry["status"] = "failed"
            failed += 1
            tail = (done.stdout or done.stderr or "").strip().splitlines()[-6:]
            print(f"           FAILED (exit {done.returncode})", file=sys.stderr)
            for line in tail:
                print(f"           {line}", file=sys.stderr)
        results.append(entry)

    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{published} published · {skipped} skipped · {failed} failed "
          f"→ {args.results}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
