#!/usr/bin/env python3
"""Hand tonight's finished HD-1910 policies over to the publisher.

The queue trains and exports; it deliberately does NOT publish. This writes one
row per queue job: where the ONNX is, where the run directory is, the preview
clip if one was rendered, and the exact `publish_from_run.py` command to run.

    python D:\\duck\\share\\tools\\night_publish_handover.py
    python D:\\duck\\share\\tools\\night_publish_handover.py --json out.json

The status comes from `night_snapshot.py`, not from the queue's state file: that
file is only flushed when a job finishes, so at 01:20 it still described
12-04/12-05 while two HD-1910 jobs were 300 iterations in.

Two things the publisher should know that the state file does not spell out:

* **The servo.** The task id ends in `-HD1910`, and `publish/cli.py::_servos_for`
  reads the manifest's `servos` off that suffix — so the manifest says `hd1910`
  without anyone passing a flag. The XL330 policies published earlier keep
  `xl330`; the two sets never collide, and the repo names carry the same suffix.
* **The checkpoint to resume from.** Every run saves `model_<N>.pt` every 100
  iterations, so a job that did not finish still has a usable checkpoint: resume
  the SAME task with `--agent.load-checkpoint <ckpt> --agent.resume True`. A
  checkpoint from a DIFFERENT task is a warm start and needs
  `MICRODUCK_WARM_START=1` instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import night_snapshot  # noqa: E402  (same directory)

DUCK = Path("D:/duck")
STATE = DUCK / "share" / "night_state_hd1910.json"
QUEUE = DUCK / "share" / "night_queue_hd1910.json"
POINTER = DUCK / "share" / "night_active_queue.json"
PLAN = DUCK / "share" / "night_publish_plan.json"
VIDEODIR = DUCK / "logs" / "night" / "video"
PUBLISH = "scripts/publish_from_run.py"


def active_queue() -> tuple[Path, Path]:
    """The queue and the state file of the night that is running (or coming).

    The handover writes the pointer at 09:10, so following it keeps this file in
    step with the night instead of describing the night that already ran.
    """
    queue, state = QUEUE, STATE
    try:
        pointer = json.loads(POINTER.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        pointer = {}
    if pointer.get("queue"):
        queue = Path(pointer["queue"])
    if pointer.get("state"):
        state = Path(pointer["state"])
    return queue, state

#: Families that train the WHEELED duck (see night_publish_plan.py for why).
ROLLERS_TASKS = (
    "Mjlab-RollerStandUp-Flat-MicroDuck",
    "Mjlab-RollerSlope-Flat-MicroDuck",
    "Mjlab-RollerCrouch-Flat-MicroDuck",
    "Mjlab-Velocity-Swizzle-MicroDuck",
    "Mjlab-Velocity-Flat-MicroDuck-Rollers",
)


def plan_rows() -> dict[str, dict]:
    """task id -> {repo, name, class} from the publish plan.

    The plan is the source of truth for these three, not the queue's state file:
    the running queue process still holds an OLD repo name and an OLD install
    class in memory (it loaded the queue file before the flamingo's repo name
    was corrected), and the state file is only flushed when a job finishes.
    The plan computes them from the checklist and the queue FILE, so it is
    right even while the queue is still running with the old ones.
    """
    try:
        rows = json.loads(PLAN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, dict] = {}
    for row in rows:
        repo = row.get("hd1910_repo") or ""
        out[row["task_id"]] = {
            "repo": repo,
            "name": row.get("name") or repo.split("/")[-1].replace("microduck-", "", 1),
            "class": row.get("class"),
            "needs_retrain": bool(row.get("needs_retrain")),
            "stale_attempt": bool(row.get("stale_attempt")),
        }
    return out


def preview_for(task_id: str) -> str | None:
    candidate = VIDEODIR / f"{task_id}.mp4"
    return str(candidate) if candidate.is_file() else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    queue_path, state_path = active_queue()
    snapshot = night_snapshot.build(queue_path, state_path)
    plan = plan_rows()
    rows = []

    for task_id, rec in snapshot.items():
        base = rec.get("base_task_id") or task_id.removesuffix("-HD1910")
        if base in ROLLERS_TASKS:
            # The wheeled duck: the publish plan drops it, and this file walks
            # the snapshot on its own, so it has to drop it too.
            continue
        known = plan.get(task_id, {})
        repo = known.get("repo") or f"youttiao/{rec.get('repo')}"
        name = known.get("name") or (repo.split("/")[-1].replace("microduck-", "", 1))
        klass = known.get("class") or rec.get("class")
        # A job that is retrained from zero (the flamingo v2) still has the
        # PREVIOUS attempt's weights on disk. The plan says so; those weights
        # must not be published under this repo and name.
        stale = bool(known.get("stale_attempt"))
        row = {
            "task_id": task_id,
            "family": rec.get("family"),
            "class": klass,
            "status": "待重训" if stale else rec.get("status"),
            "needs_retrain": bool(known.get("needs_retrain")),
            "stale_attempt": stale,
            "iters": rec.get("iters"),
            "envs": rec.get("envs"),
            "minutes_on_gpu": rec.get("gpu_minutes") or None,
            "run_dir": rec.get("run_dir"),
            "checkpoint": rec.get("checkpoint"),
            "onnx": rec.get("onnx"),
            "preview": preview_for(task_id),
            "log": rec.get("log"),
            "iteration": rec.get("iteration"),
            "total_iterations": rec.get("total_iterations"),
            "mean_reward": rec.get("mean_reward"),
            "servo": "hd1910",
            "repo": repo,
            "name": name,
        }
        if stale:
            row["previous_onnx"] = row.pop("onnx")
            row["previous_run_dir"] = row.pop("run_dir")
        if rec.get("run_dir") and not stale:
            cmd = [f"python {PUBLISH}", str(rec["run_dir"]),
                   "--repo", row["repo"], "--task", task_id, "--name", name]
            if klass == "C":
                # A phase policy's canonical preview is the one the DAEMON's rules
                # produce, so the publisher renders it. `--preview` and
                # `--render-preview` are two different clips and the publisher
                # refuses both at once.
                cmd += ["--render-preview"]
            elif row["preview"]:
                cmd += ["--preview", row["preview"]]
            row["publish_command"] = " ".join(cmd)
        rows.append(row)

    rows.sort(key=lambda r: (str(r["family"]), str(r["task_id"])))

    done = [r for r in rows if r["status"] == "done"]
    failed = [r for r in rows if r["status"].startswith("failed")]
    running = [r for r in rows if r["status"] == "running"]
    pending = [r for r in rows if r["status"] in ("pending", "interrupted")]

    print(f"{len(rows)} HD-1910 job(s) · {len(done)} done · {len(running)} running · "
          f"{len(failed)} failed · {len(pending)} 未开始/待重跑\n")
    for r in rows:
        if r["status"] == "pending":
            continue
        print(f"[{r['status']}] {r['family']} — {r['task_id']}")
        print(f"    iters×envs {r['iters']}×{r['envs']} · GPU {r['minutes_on_gpu']} min"
              f" · iteration {r['iteration']}")
        print(f"    onnx   {r.get('onnx') or '—'}")
        print(f"    preview {r.get('preview') or '—'}")
        print(f"    log    {r.get('log') or '—'}")
        if r.get("previous_onnx"):
            print(f"    上一轮的权重 {r['previous_onnx']}（这一轮重训之后才可发布）")
        if r.get("publish_command"):
            print(f"    publish {r['publish_command']}")
        print()

    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
