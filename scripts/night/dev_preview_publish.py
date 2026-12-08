#!/usr/bin/env python3
"""Keep the site's "训练中" panel up to date.

The panel on the website shows a policy that is still being trained: the
shortest honest answer to "how do I watch this run while it runs". The
training box is the only place that knows what the run looks like right now,
so it writes what it knows into ONE repository on the Hub
(`youttiao/microduck-training-preview`):

    status.json          what is running, what it measures, and the curve
    <name>.mp4           the clip: right stance, then left stance

and the site reads that file. Nothing here publishes a policy: the preview
repository carries no `policy.onnx`, no manifest and no tag, so it never turns
up in the catalogue and nothing can install it by accident.

Every round:

1. find the newest checkpoint of the run;
2. export it on the CPU (the GPU is busy training);
3. render the clip -- both stances, each starting from the home pose;
4. measure it with the primary instrument (contact sensor + clearance over
   the other foot), which is the only way to tell "standing on one foot" from
   "both feet on the floor";
5. write `status.json` and upload it with the clip.

    python dev_preview_publish.py --once
    python dev_preview_publish.py --loop --every 2400
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DUCK = Path("D:/duck")
RUNS = DUCK / "runs"
RL = DUCK / "repos" / "microduck_rl"
RL_PY = RL / ".venv" / "Scripts" / "python.exe"
sys.path.insert(0, str(RUNS))
import flamingo_measure  # noqa: E402  - the measurement helpers live next to this script
#: The run family: every run of the flamingo cycle task on the HD-1910.
FAMILY = RL / "logs" / "rsl_rl" / "flamingocyclehard_flat_hd1910"
V1_RUN = (RL / "logs" / "rsl_rl" / "flamingocyclehard_flat_hd1910" /
          "2026-12-08_00-52-11_flamingocyclehard_flat_hd1910")
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"
TAG = "v2-ramp"
TOTAL_ITERS = 4500
REPO = "youttiao/microduck-training-preview"
STATE = DUCK / "share" / "dev_preview_state.json"
V1_VERDICT = RUNS / "verdict_it4500.json"
V1_TRAJECTORY = DUCK / "share" / "flamingo_v1_trajectory_verdict.json"
V2_TRAJECTORY = DUCK / "share" / f"flamingo_{TAG}_trajectory_verdict.json"


def v2_run_dir() -> Path:
    """The run directory the training is writing to RIGHT NOW.

    A run that is resumed writes its checkpoints into a NEW directory (the
    13:08 restart of the 10:29 run put model_1900 and everything after it into
    `2026-12-08_13-08-47_...`), so the directory cannot be written down: it is
    the newest one in the family that has checkpoints in it.
    """
    runs = [d for d in FAMILY.iterdir()
            if d.is_dir() and list(d.glob("model_*.pt"))]
    if not runs:
        return FAMILY
    runs.sort(key=lambda d: d.stat().st_mtime)
    return runs[-1]


#: The run the training is writing to. Resolved on every use, not once at
#: import: the directory changes when the run is resumed.
# (see `v2_run_dir()` -- there is deliberately no module-level snapshot.)

#: How many clips the preview repository keeps. Enough to see the trend, not
#: enough to turn the Hub into a video dump.
KEEP_CLIPS = 3

#: The points the panel's curve is made of. The newest checkpoint is always
#: measured; these fill in the history so the curve shows the SHAPE of the run
#: (which is where the trouble shows up -- v1 lost its weak side somewhere
#: between iteration 1800 and 2800, and a curve is what says so).
LADDER = (100, 300, 500, 700, 1000, 1500, 2000, 2500, 2800, 3200, 3600, 4000, 4499)

INSTRUMENT = "接触传感器（着没着地）+ 相对另一只脚的离地高度"


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def token() -> str:
    """The Hub token: the environment first, then the file the login wrote."""
    value = os.environ.get("HF_TOKEN", "").strip()
    if value:
        return value
    for candidate in (Path.home() / ".cache" / "huggingface" / "token",
                      Path.home() / ".huggingface" / "token"):
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8").strip()
            if text:
                return text
    return ""


def latest_checkpoint(run_dir: Path) -> Path | None:
    ckpts = [p for p in run_dir.glob("model_*.pt") if p.stat().st_size > 0]
    if not ckpts:
        return None
    ckpts.sort(key=lambda p: int(p.stem.split("_")[1]))
    return ckpts[-1]


def run(cmd: list[str], timeout: float) -> int:
    stamp("run: " + " ".join(str(c) for c in cmd))
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
    try:
        done = subprocess.run([str(c) for c in cmd], cwd=str(DUCK), capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        stamp(f"TIMEOUT after {timeout}s")
        return 124
    for line in ((done.stdout or "") + (done.stderr or "")).splitlines()[-8:]:
        print("   " + line, flush=True)
    return done.returncode


def long_sample(iteration: int) -> None:
    """The long sample of one checkpoint: the fall rate and the single support.

    It is measured once and kept; a point that is already in the trajectory
    file is skipped.

    The queue session's scheduled job writes the SAME file (same script, same
    tag), so the numbers of one run and of the other end up side by side and
    can be compared point by point. Two writers on one file is a lost update
    waiting to happen: if the file was written in the last three minutes,
    somebody is in the middle of a round, and this one stands aside.
    """
    if str(iteration) in flamingo_measure.long_sample("v2-ramp"):
        return
    path = DUCK / "share" / "flamingo_v2-ramp_trajectory_verdict.json"
    if path.is_file() and time.time() - path.stat().st_mtime < 180:
        stamp("the long-sample file was just written; that round is not mine")
        return
    run([str(RL_PY), str(RUNS / "measure_trajectory_verdict.py"),
         "--run-dir", str(v2_run_dir()), "--tag", "v2-ramp", "--iters", str(iteration),
         "--seconds", "120"], 3600)


def measure(iteration: int) -> dict | None:
    """Measure one checkpoint: the hold (per-side posture) and the long sample.

    The per-side numbers come from the HOLD -- the scripted command, from the
    pose the robot is in when the daemon writes the posture flag. The long
    sample adds the fall rate.
    """
    hold = flamingo_measure.hold("v2", iteration, v2_run_dir())
    if hold is None:
        return None
    long_record = flamingo_measure.long_sample("v2-ramp").get(str(iteration)) or {}
    return {
        "iteration": iteration,
        "sides": hold.get("sides") or {},
        "instrument": flamingo_measure.HOLD_INSTRUMENT,
        "single_support_pct": long_record.get("correct_single_support_pct"),
        "both_down_pct": long_record.get("both_down_while_asked_pct"),
        "fall_rate": long_record.get("fall_rate_per_1000_steps"),
    }


def curve(rows: dict) -> list[dict]:
    """The measured points as the chart wants them."""
    out: list[dict] = []
    for key, record in sorted(rows.items(), key=lambda kv: int(kv[0])):
        sides = record.get("per_side") or {}
        values = [row.get("mean_swing_clearance_mm") for row in sides.values()
                  if isinstance(row.get("mean_swing_clearance_mm"), (int, float))]
        if not values:
            continue
        out.append({
            "iteration": int(key),
            "best_mm": round(max(values), 1),
            "weak_mm": round(min(values), 1),
            "single_support_pct": record.get("correct_single_support_pct"),
            "both_down_pct": record.get("both_down_while_asked_pct"),
        })
    return out


def published_v1() -> dict | None:
    """The published v1: what the run is being compared against.

    Measured with the SAME instrument as the run in progress -- the hold of the
    final checkpoint -- so the two rows of the table are one ruler, not two.
    """
    hold = flamingo_measure.hold("v1", 4499, V1_RUN)
    if hold is None:
        return None
    long_record = flamingo_measure.long_sample("v1").get("4499") or {}
    published = {
        "label": "已上架的 v1（4500 轮）",
        "sides": hold.get("sides") or {},
        "single_support_pct": long_record.get("correct_single_support_pct"),
        "both_down_pct": long_record.get("both_down_while_asked_pct"),
        "fall_rate": long_record.get("fall_rate_per_1000_steps"),
    }
    points = flamingo_measure.hold_points("v1")
    if points:
        published["trajectory"] = points
    return published


def render_clip(iteration: int) -> Path | None:
    """The clip: right stance, then left stance, each from the home pose."""
    out = DUCK / "logs" / "night" / "video" / f"flamingo-{TAG}-it{iteration}-stages.mp4"
    if out.is_file() and out.stat().st_size > 0:
        stamp(f"the clip is already rendered: {out.name}")
        return out
    cmd = [str(RL_PY), str(RUNS / "render_flamingo_stages.py"),
           "--checkpoint", str(v2_run_dir() / f"model_{iteration}.pt"),
           "--out", str(out)]
    if run(cmd, 2400) != 0 or not out.is_file():
        return None
    return out


def build_status(iteration: int, record: dict, clip: Path | None) -> dict:
    sides = record.get("sides") or {}
    published = published_v1()
    status = {
        "updated_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
        "source": f"microduck_rl · {v2_run_dir().name}",
        "runs": [
            {
                "task_id": TASK,
                "label": "flamingo v2 · ramp 奖励（HD-1910）",
                "iteration": iteration,
                "total_iters": TOTAL_ITERS,
                "updated_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
                "instrument": record.get("instrument") or INSTRUMENT,
                "clip": clip.name if clip else None,
                "clip_label": f"第 {iteration} 轮 · 右脚站 5 秒 → 左脚站 5 秒",
                "sides": sides,
                "single_support_pct": record.get("single_support_pct"),
                "both_down_pct": record.get("both_down_pct"),
                "fall_rate": record.get("fall_rate"),
                "note": ("这一轮把摆动脚的高度奖励改成 ramp（贴地时也有梯度），"
                         "并要求「支撑脚着地 + 摆动脚离地 6 cm 以上」才算成功；"
                         "目标是两侧都抬得起来，而不是只有一侧。"),
                "trajectory": flamingo_measure.hold_points("v2"),
            },
        ],
    }
    if published:
        status["runs"][0]["published"] = published
    return status


def upload(status: dict, clip: Path | None) -> bool:
    """Write the status file and the clip into the preview repository."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        stamp(f"huggingface_hub is not available ({exc})")
        return False
    api = HfApi(token=token() or None)
    try:
        api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
    except Exception as exc:  # noqa: BLE001 - the network is not the point here
        stamp(f"could not create the preview repository: {exc}")
        return False

    status_path = DUCK / "share" / "_preview_status.json"
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        api.upload_file(
            path_or_fileobj=str(status_path),
            path_in_repo="status.json",
            repo_id=REPO,
            repo_type="model",
            commit_message=f"training preview: {status['runs'][0]['label']} "
                           f"it{status['runs'][0]['iteration']}",
        )
        if clip is not None and clip.is_file():
            api.upload_file(
                path_or_fileobj=str(clip),
                path_in_repo=clip.name,
                repo_id=REPO,
                repo_type="model",
                commit_message=f"training preview clip: it{status['runs'][0]['iteration']}",
            )
    except Exception as exc:  # noqa: BLE001
        stamp(f"the upload failed: {exc}")
        return False

    # Keep the repository small: the newest clips, and nothing older.
    try:
        files = [f for f in api.list_repo_files(REPO, repo_type="model")
                 if f.endswith(".mp4")]
        for name in sorted(files)[:-KEEP_CLIPS]:
            api.delete_file(name, repo_id=REPO, repo_type="model")
            stamp(f"removed the old clip {name}")
    except Exception as exc:  # noqa: BLE001 - tidying up is not worth failing over
        stamp(f"could not tidy the old clips: {exc}")
    return True


def fill_ladder(limit: int = 2) -> None:
    """Measure the ladder points that the run has already reached.

    The curve on the panel is worth little with one point on it: what the user
    needs to see is the SHAPE of the run, and where the shape breaks (v1 lost
    its weak side between it1800 and it2800). So every round also measures the
    next missing ladder points -- the ones whose checkpoint already exists --
    with the same instrument as the newest checkpoint.

    Only a couple per round: the training box is busy training, and the
    measurement runs on the CPU.
    """
    missing = [
        it for it in LADDER
        if (v2_run_dir() / f"model_{it}.pt").is_file()
        and not (DUCK / "share" / "hold" / f"v2-it{it}.json").is_file()
    ]
    for iteration in missing[:limit]:
        stamp(f"measuring the ladder point it {iteration}")
        hold = flamingo_measure.hold("v2", iteration, v2_run_dir())
        if hold is None:
            stamp(f"the hold measurement of it {iteration} failed")


def state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--once", action="store_true", help="one round and stop")
    ap.add_argument("--loop", action="store_true", help="keep going")
    ap.add_argument("--every", type=float, default=2400.0, help="seconds between rounds")
    ap.add_argument("--force", action="store_true", help="publish even if this iteration is up")
    args = ap.parse_args(argv)

    while True:
        try:
            fill_ladder()
            ckpt = latest_checkpoint(v2_run_dir())
            if ckpt is None:
                stamp("no checkpoint yet")
            else:
                iteration = int(ckpt.stem.split("_")[1])
                done = state()
                record: dict | None = None
                clip: Path | None = None
                fresh = args.force or str(iteration) != str(done.get("published_iteration"))
                if fresh:
                    stamp(f"the newest checkpoint is it {iteration}")
                    if flamingo_measure.hold("v2", iteration, v2_run_dir()) is None:
                        stamp("the hold measurement failed")
                    else:
                        long_sample(iteration)
                        record = measure(iteration)
                        clip = render_clip(iteration) if record else None
                else:
                    # The clip is already rendered; only the curve may have grown.
                    stamp(f"it {iteration} is already published; refreshing the curve")
                    record = measure(iteration)
                    clip = render_clip(iteration)
                if record:
                    status = build_status(iteration, record, clip)
                    if upload(status, clip):
                        STATE.write_text(json.dumps(
                            {"published_iteration": iteration,
                             "at": datetime.now().isoformat(timespec="seconds")},
                            ensure_ascii=False, indent=2), encoding="utf-8")
                        stamp(f"published it {iteration} to {REPO}")
        except Exception as exc:  # noqa: BLE001 - a broken round must not kill the loop
            stamp(f"this round failed: {exc}")

        if not args.loop:
            return 0
        time.sleep(max(60.0, args.every))


if __name__ == "__main__":
    sys.exit(main())
