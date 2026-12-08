#!/usr/bin/env python3
"""Finish the flamingo v2 run -- measure it, choose the honest checkpoint, publish it.

v1 (the first HD-1910 run) is on the Hub and it stands on ONE foot on one side
and keeps BOTH feet on the floor on the other. v2 is the same family trained
from scratch with `fl_swing_foot_clear shape="ramp"` and
`fl_single_support_success min_clearance=0.06`: the ramp keeps a constant
gradient where the Gaussian had none (at 10 mm above the floor the Gaussian's
gradient is 3400x weaker than at the target), so a foot that has come down is
still pushed back up.

What this pipeline does, in order:

1. wait for the run to finish (the last checkpoint, and the queue's own export);
2. measure SEVERAL checkpoints with the primary instrument (the contact sensor
   plus the clearance over the other foot -- not the absolute foot height, which
   a hop can fake) -- v1's own trajectory shows the policy can lose a side in
   the middle of training, so the last checkpoint is not automatically the best
   one;
3. pick the checkpoint that stands on one foot on BOTH sides;
4. compare it with the published v1: it must not be worse on the good side,
   the single-support rate or the fall rate, and the WEAK side must actually be
   fixed -- a v2 that is as one-sided as v1 is not a fix, and it is not
   published as one;
5. publish it to the NEW repo `youttiao/microduck-flamingo-cycle-hd1910-v2`
   under the name `flamingo-cycle-hard-hd1910-v2` (never --force; v1 stays).

    python finish_flamingo_v2.py --timeout 21600
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DUCK = Path("D:/duck")
RUNS = DUCK / "runs"
RL = DUCK / "repos" / "microduck_rl"
SIM = DUCK / "repos" / "microduck-sim"
sys.path.insert(0, str(RUNS))
import flamingo_measure  # noqa: E402  - the measurement helpers live next to this script
RL_PY = RL / ".venv" / "Scripts" / "python.exe"
SIM_PY = SIM / ".venv" / "Scripts" / "python.exe"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"
FAMILY_DIR = RL / "logs" / "rsl_rl" / "flamingocyclehard_flat_hd1910"
V1_RUN = FAMILY_DIR / "2026-12-08_00-52-11_flamingocyclehard_flat_hd1910"
STATE = DUCK / "share" / "night_state_hd1910.json"
PLAN = DUCK / "share" / "night_publish_plan.json"
V1_VERDICTS = [RUNS / "verdict_it4500.json",
               DUCK / "share" / "flamingo_verdict_hd1910_final.json"]
OUT = RUNS / "flamingo_v2_result.json"
MEASURED = RUNS / "flamingo_v2_measured.json"
LABEL = "v2-ramp"
TRAJECTORY = DUCK / "share" / f"flamingo_{LABEL}_trajectory_verdict.json"
STAGE_ROOT = RUNS / "flamingo_v2_publish"

#: The checkpoints to measure, in the order they are tried.  The last one is the
#: end of the run; the earlier ones are there because v1 lost a side somewhere
#: between iteration 1800 and 2800, and a run that does the same thing should be
#: published from the iteration where it was still good -- or not at all.
CANDIDATES = [2800, 3600, 4499]

#: The publish gate for v2.  The weak side is a HARD floor here, unlike in v1's
#: gate: v1's asymmetry is a documented fact about a published policy, but v2
#: exists to fix exactly that, so a v2 that still has one side on the floor is
#: not published at all.
GATE = {
    "min_mean_clearance_each_side_mm": 60.0,   # the ramp target itself
    "min_stance_down_frac": 0.90,             # the standing foot really stays down
    "max_swing_down_frac": 0.10,              # the swing foot really leaves the floor
    "min_correct_single_support_pct": 85.0,
    "max_both_down_while_asked_pct": 10.0,
    "max_fall_rate_per_1000": 1.5,
}

#: What "the weak side is fixed" means, against the published v1: at least this
#: many times the weak side's clearance, and above the same 60 mm floor.
WEAK_SIDE_FACTOR = 3.0

#: How much worse than v1 v2 may be on the numbers v1 is good at.
NOT_WORSE_SLACK = 1.0

#: The margins those comparisons need, because the two instruments are not
#: noiseless and a comparison that trips over noise is not a gate:
#:
#: * the HOLD moves by a few millimetres between two runs of the SAME
#:   checkpoint (v2 it700 measured 186.7/181.9 mm once and 180.3/181.1 mm
#:   another time, same ONNX, same seed) -- so "the good side got worse" has
#:   to mean "worse by more than the wiggle";
#: * the long sample is 120 s of commands, about 6000 steps: a fall rate of
#:   0.2/1000 is ONE fall and 0.8/1000 is FIVE falls. Counting one to five
#:   events carries +-50% or more of Poisson noise, so the two rates cannot be
#:   told apart at the tenth of a unit. FALL_NOISE_SLACK is about six extra
#:   falls in the sample; below that, the comparison does not bite.
#:
#: The absolute limits in GATE do the real work: a v2 that really is more
#: fragile is caught by the fall-rate limit (1.5/1000) whatever v1 says, and a
#: v2 that really is worse at standing is caught by the 60 mm floor. These
#: margins only stop a noise-level difference from refusing a good policy.
CLEARANCE_NOISE_MM = 10.0
SINGLE_SUPPORT_NOISE_PCT = 3.0
FALL_NOISE_SLACK = 1.0


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path, timeout: float, env_extra: dict | None = None) -> int:
    stamp("run: " + " ".join(str(c) for c in cmd))
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
    if env_extra:
        env.update(env_extra)
    try:
        done = subprocess.run([str(c) for c in cmd], cwd=str(cwd), capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        stamp(f"TIMEOUT after {timeout}s")
        return 124
    for line in ((done.stdout or "") + (done.stderr or "")).splitlines()[-12:]:
        print("   " + line, flush=True)
    return done.returncode


# -- the run and its state -------------------------------------------------------------------

def state_record() -> dict:
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return (state.get("jobs") or {}).get(TASK) or {}


def find_run_dir(explicit: Path | None = None) -> Path | None:
    """The v2 run directory: the newest one that is not v1's."""
    if explicit:
        return explicit if explicit.is_dir() else None
    if not FAMILY_DIR.is_dir():
        return None
    runs = [d for d in FAMILY_DIR.iterdir()
            if d.is_dir() and list(d.glob("model_*.pt"))]
    if not runs:
        return None
    runs.sort(key=lambda d: d.stat().st_mtime)
    return runs[-1]


def wait_for_training(run_dir: Path, deadline: float) -> int | None:
    """The iteration the run ended on: the last checkpoint it wrote.

    The training is over when the run's LAST checkpoint (`model_4499.pt` for a
    4500-iteration job) is on disk and has stopped growing -- a file that is
    still being written is not a checkpoint yet.  The queue's own "done" record
    is nice to have (it means the export ran too), but the training is what
    this pipeline measures.
    """
    last: int | None = None
    while time.time() < deadline:
        ckpts = sorted(run_dir.glob("model_*.pt"),
                       key=lambda p: int(p.stem.split("_")[1]))
        if ckpts:
            newest = ckpts[-1]
            iteration = int(newest.stem.split("_")[1])
            stable = time.time() - newest.stat().st_mtime > 60
            if stable and iteration != last:
                last = iteration
                stamp(f"the run's newest checkpoint is {iteration} ({newest.name})")
            rec = state_record()
            if stable and rec.get("status") == "done" and rec.get("onnx"):
                stamp(f"the queue finished the job: {rec.get('onnx')}")
                return iteration
            final = run_dir / "model_4499.pt"
            if stable and final.is_file():
                stamp("the last checkpoint of a 4500-iteration run is there: the training is over")
                return iteration
        time.sleep(30)
    return last


# -- measuring ------------------------------------------------------------------------------

def measure(run_dir: Path, iteration: int, seconds: float) -> dict | None:
    """One checkpoint, measured with the two instruments.

    The per-side posture comes from the HOLD -- the scripted command, from the
    pose the robot is in when the daemon writes the posture flag. The long
    sample adds the fall rate and how often the stance is held.
    """
    hold = flamingo_measure.hold("v2", iteration, run_dir)
    if hold is None:
        stamp(f"it {iteration}: the hold measurement failed")
        return None
    long_record = flamingo_measure.long_sample("v2-ramp").get(str(iteration)) or {}
    if not long_record:
        # The queue session's scheduled job writes the SAME file (same script,
        # same tag), so the two of us are the same ruler on the same points.
        # Two writers on one file lose an update; if the file was touched in
        # the last three minutes, somebody is in the middle of a round.
        path = DUCK / "share" / "flamingo_v2-ramp_trajectory_verdict.json"
        if path.is_file() and time.time() - path.stat().st_mtime < 180:
            stamp(f"it {iteration}: the long-sample file was just written; "
                  "another round is in flight, waiting for it")
            time.sleep(200)
            long_record = flamingo_measure.long_sample("v2-ramp").get(str(iteration)) or {}
    if not long_record:
        stamp(f"it {iteration}: measuring the long sample (the fall rate)")
        code = run([str(RL_PY), str(RUNS / "measure_trajectory_verdict.py"),
                    "--run-dir", str(run_dir), "--tag", "v2-ramp",
                    "--iters", str(iteration), "--seconds", str(seconds)], DUCK, timeout=3600)
        long_record = flamingo_measure.long_sample("v2-ramp").get(str(iteration)) or {}
    record = {
        "iteration": iteration,
        "checkpoint": str(run_dir / f"model_{iteration}.pt"),
        "onnx": hold.get("onnx"),
        "instrument": flamingo_measure.HOLD_INSTRUMENT,
        "per_side": hold.get("sides") or {},
        "fall_rate_per_1000_steps": long_record.get("fall_rate_per_1000_steps"),
        "correct_single_support_pct": long_record.get("correct_single_support_pct"),
        "both_down_while_asked_pct": long_record.get("both_down_while_asked_pct"),
    }
    for name, row in record["per_side"].items():
        stamp(f"it {iteration} · {name}: clearance "
              f"{row.get('mean_swing_clearance_mm')} mm (max {row.get('max_swing_clearance_mm')}) "
              f"· stance down {row.get('stance_down_frac')} "
              f"· swing down {row.get('swing_down_frac')} "
              f"· roll {row.get('mean_roll_deg')}°")
    stamp(f"it {iteration}: single support {record['correct_single_support_pct']}% · "
          f"fall {record['fall_rate_per_1000_steps']}/1000")
    return record


# -- the gate and the comparison ---------------------------------------------------------------

def sides_of(record: dict) -> dict:
    return record.get("per_side") or {}


def gate(record: dict) -> tuple[bool, list[str]]:
    """Is this checkpoint a flamingo that stands on one foot on BOTH sides?"""
    reasons: list[str] = []
    sides = sides_of(record)
    for name, row in sorted(sides.items()):
        mean = row.get("mean_swing_clearance_mm")
        if mean is None:
            reasons.append(f"{name}: not measured")
            continue
        if mean < GATE["min_mean_clearance_each_side_mm"]:
            reasons.append(f"{name}: swing foot clears the floor by only "
                           f"{mean:.0f} mm (< {GATE['min_mean_clearance_each_side_mm']:.0f})")
        stance_down = row.get("stance_down_frac")
        if stance_down is not None and stance_down < GATE["min_stance_down_frac"]:
            reasons.append(f"{name}: the standing foot is off the floor in "
                           f"{(1 - stance_down) * 100:.0f}% of the hold "
                           f"(> {(1 - GATE['min_stance_down_frac']) * 100:.0f}%)")
        swing_down = row.get("swing_down_frac")
        if swing_down is not None and swing_down > GATE["max_swing_down_frac"]:
            reasons.append(f"{name}: the swing foot is still on the floor in "
                           f"{swing_down * 100:.0f}% of the hold "
                           f"(> {GATE['max_swing_down_frac'] * 100:.0f}%)")
    single = record.get("correct_single_support_pct")
    if single is None or single < GATE["min_correct_single_support_pct"]:
        reasons.append(f"holds single support {single}% "
                       f"(< {GATE['min_correct_single_support_pct']}%)")
    both = record.get("both_down_while_asked_pct")
    if both is not None and both > GATE["max_both_down_while_asked_pct"]:
        reasons.append(f"both feet stay on the floor for {both}% of the one-foot frames "
                       f"(> {GATE['max_both_down_while_asked_pct']}%)")
    fall = record.get("fall_rate_per_1000_steps")
    if fall is None or fall > GATE["max_fall_rate_per_1000"]:
        reasons.append(f"falls over {fall} per 1000 steps "
                       f"(> {GATE['max_fall_rate_per_1000']})")
    return (not reasons), reasons


def load_v1() -> dict | None:
    """The published v1, measured with the SAME instrument as v2.

    The hold of its final checkpoint is the yardstick: two rows of the same
    table, one ruler. (The long sample's per-side numbers are not used for
    this: the task's command zeroes the side half the time, and those frames
    are not about a side.)
    """
    hold = flamingo_measure.hold("v1", 4499, V1_RUN)
    if hold is None:
        stamp("the published v1 could not be measured with the hold instrument")
        return None
    long_record = flamingo_measure.long_sample("v1").get("4499") or {}
    stamp("the published v1's measurement: the hold of its final checkpoint")
    return {
        "per_side": hold.get("sides") or {},
        "correct_single_support_pct": long_record.get("correct_single_support_pct"),
        "both_down_while_asked_pct": long_record.get("both_down_while_asked_pct"),
        "fall_rate_per_1000_steps": long_record.get("fall_rate_per_1000_steps"),
    }


def compare_with_v1(record: dict, v1: dict | None) -> tuple[bool, list[str]]:
    """v2 must not be worse than v1 -- and the weak side must be FIXED."""
    if not v1:
        return True, ["no v1 measurement to compare against"]
    problems: list[str] = []

    def clears(stats: dict) -> dict:
        out = {}
        for name, row in (stats.get("per_side") or {}).items():
            value = row.get("mean_swing_clearance_mm")
            if isinstance(value, (int, float)):
                out[name] = float(value)
        return out

    v1_sides, v2_sides = clears(v1), clears(record)
    v1_best = max(v1_sides.values()) if v1_sides else 0.0
    v1_worst = min(v1_sides.values()) if v1_sides else 0.0
    v2_best = max(v2_sides.values()) if v2_sides else 0.0
    v2_worst = min(v2_sides.values()) if v2_sides else 0.0

    if v2_best + CLEARANCE_NOISE_MM < v1_best:
        problems.append(f"the good side got worse: {v2_best:.1f} mm < v1 {v1_best:.1f} mm")
    v1_single = v1.get("correct_single_support_pct") or 0.0
    v2_single = record.get("correct_single_support_pct") or 0.0
    if v2_single + SINGLE_SUPPORT_NOISE_PCT < v1_single:
        problems.append(f"single support got worse: {v2_single}% < v1 {v1_single}%")
    v1_fall = v1.get("fall_rate_per_1000_steps") or 0.0
    v2_fall = record.get("fall_rate_per_1000_steps") or 0.0
    if v2_fall > v1_fall + FALL_NOISE_SLACK:
        problems.append(f"it falls over more often: {v2_fall}/1000 > v1 {v1_fall}/1000")
    if v2_worst < max(GATE["min_mean_clearance_each_side_mm"], v1_worst * WEAK_SIDE_FACTOR):
        problems.append(f"the weak side is not fixed: {v2_worst:.1f} mm "
                        f"(v1 {v1_worst:.1f} mm, needs "
                        f"{max(GATE['min_mean_clearance_each_side_mm'], v1_worst * WEAK_SIDE_FACTOR):.1f} mm)")
    return (not problems), problems


# -- publishing ---------------------------------------------------------------------------------

def stage(run_dir: Path, iteration: int, onnx: Path) -> Path:
    """A directory that holds exactly the checkpoint being published.

    The publisher reads the run directory: the newest `.onnx` in it is the
    policy, and the newest checkpoint written before that ONNX is the one the
    manifest names.  Publishing a checkpoint that is NOT the last one therefore
    needs its own directory -- otherwise the manifest would claim the last
    iteration while carrying earlier weights.
    """
    stage_dir = STAGE_ROOT / run_dir.name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "params").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run_dir / f"model_{iteration}.pt", stage_dir / f"model_{iteration}.pt")
    shutil.copyfile(onnx, stage_dir / f"{run_dir.name}.onnx")
    env_yaml = run_dir / "params" / "env.yaml"
    if env_yaml.is_file():
        shutil.copyfile(env_yaml, stage_dir / "params" / "env.yaml")
    stamp(f"staged {stage_dir} (model_{iteration}.pt + the ONNX exported from it)")
    return stage_dir


def render_preview(onnx: Path, iteration: int) -> Path | None:
    """A clip that shows BOTH stances.

    The published v1's clip holds one stance, which is enough to show a duck
    standing on one foot -- but v2's whole claim is that it does that on both
    sides.  So the clip is rendered twice, once per side, and the two halves
    are put next to each other.
    """
    outdir = DUCK / "logs" / "night" / "video"
    outdir.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    for side, label in ((1, "right-stance"), (-1, "left-stance")):
        part = outdir / f"flamingo-v2-it{iteration}-{label}.mp4"
        code = run([SIM / ".venv" / "Scripts" / "render-policy.exe", "--onnx", onnx,
                    "--out", part, "--task-id", TASK, "--install-class", "b",
                    "--servos", "hd1910", "--twist", f"1,{side},0",
                    "--duration-s", "5", "--fps", "25"], SIM, timeout=1800)
        if code != 0 or not part.is_file():
            stamp(f"the {label} clip failed to render")
            return None
        parts.append(part)
    return concat_videos(parts, outdir / f"flamingo-v2-it{iteration}-both.mp4")


def concat_videos(parts: list[Path], out: Path) -> Path | None:
    """Put the two halves of the clip side by side, in time."""
    try:
        import imageio.v3 as iio
        import numpy as np
    except ImportError:
        stamp("imageio is not available -- the preview stays a single stance")
        return None
    frames: list = []
    for part in parts:
        try:
            frames.extend(list(iio.imiter(part)))
        except Exception as exc:  # noqa: BLE001 - any decoder problem is fatal here
            stamp(f"could not read {part.name} ({exc})")
            return None
    if not frames:
        return None
    iio.imwrite(str(out), np.stack(frames), fps=25)
    stamp(f"preview: {out} ({out.stat().st_size // 1024} KB, {len(frames)} frames)")
    return out


def write_measured(record: dict, v1: dict | None) -> str:
    """The measurement the description is written from."""
    sides = sides_of(record)
    best = max(sides, key=lambda s: sides[s].get("mean_swing_clearance_mm") or 0.0, default="")
    worst = min(sides, key=lambda s: sides[s].get("mean_swing_clearance_mm") or 0.0, default="")
    best_mean = (sides.get(best) or {}).get("mean_swing_clearance_mm") or 0.0
    worst_mean = (sides.get(worst) or {}).get("mean_swing_clearance_mm") or 0.0
    support = sides.get(best) or {}
    swing_support = sides.get(worst) or {}
    # "right_stance" -> the RIGHT foot is the one that stays down.
    support_foot = best.replace("_stance", "") or "right"
    worst_foot = worst.replace("_stance", "") or "left"

    description = (
        "Stand on one foot on command and come back to a two-foot stand: "
        "twist = [flag, side, 0] (flag 1 = one foot, side +1 = the right foot stays down, "
        "-1 = the left one). Trained locally against the Feetech HD-1910 servos "
        f"(4500 iterations, 4096 envs, checkpoint {record.get('iteration')}). "
        "This is the version with the ramp-shaped swing-foot reward: the foot that has come "
        "down is still pushed back up instead of losing the gradient near the floor. "
        f"Measured in simulation: on the {support_foot} foot it holds "
        f"the one-foot stand for {support.get('correct_single_support_pct')}% of the frames with "
        f"the swing foot ~{best_mean / 10:.1f} cm above the floor, and on the {worst_foot} foot it "
        f"holds for {swing_support.get('correct_single_support_pct')}% with the swing foot "
        f"~{worst_mean / 10:.1f} cm up."
    )
    measured = {
        "task": TASK,
        "label": LABEL,
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "onnx": record.get("onnx"),
        "checkpoint": record.get("checkpoint"),
        "iteration": record.get("iteration"),
        "sides": sides,
        "best_side": best,
        "worst_side": worst,
        "fall_rate_per_1000_steps": record.get("fall_rate_per_1000_steps"),
        "correct_single_support_pct": record.get("correct_single_support_pct"),
        "both_feet_planted_pct": record.get("both_down_while_asked_pct"),
        "one_foot_frames_neither_foot_down_pct": record.get("one_foot_frames_neither_down_pct"),
        "gate": {"limits": GATE, "ok": True},
        "description": description,
        "stats": record,
    }
    if v1:
        v1_sides = {name: row.get("mean_swing_clearance_mm")
                    for name, row in (v1.get("swing_foot_detail") or {}).items()}
        measured["v1_for_comparison"] = {
            "sides_mean_clearance_mm": v1_sides,
            "correct_single_support_pct": v1.get("correct_single_support_pct"),
            "both_down_while_asked_pct": v1.get("both_down_while_asked_pct"),
            "fall_rate_per_1000_steps": v1.get("fall_rate_per_1000_steps"),
        }
    MEASURED.write_text(json.dumps(measured, ensure_ascii=False, indent=2), encoding="utf-8")
    stamp("description: " + description)
    return description


def publish(stage_dir: Path, preview: Path | None) -> int:
    """Publish through the plan, with the staged run dir and the preview."""
    code = run([str(SIM_PY), str(DUCK / "share" / "tools" / "night_publish_plan.py"),
                "--json", str(PLAN)], DUCK / "share" / "tools", timeout=900)
    if code != 0:
        stamp("could not rebuild the publish plan")
        return code
    try:
        rows = json.loads(PLAN.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        stamp(f"could not read the plan ({exc})")
        return 1
    patched = False
    for row in rows:
        if row.get("task_id") != TASK:
            continue
        row["run_dir"] = str(stage_dir)
        if preview is not None:
            row["preview"] = str(preview)
        # The training is over -- the final checkpoint was measured -- so the
        # family is not "still running" any more.  The queue's own record can
        # lag behind by the time it takes to export the ONNX.
        if str(row.get("status")) != "done":
            stamp(f"the plan still says '{row.get('status')}' for this family; "
                  "the training is finished, so it is marked done")
            row["status"] = "done"
        patched = True
    if not patched:
        stamp(f"the plan has no row for {TASK}")
        return 1
    PLAN.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    stamp(f"the plan now points at {stage_dir}")

    cmd = [str(SIM_PY), str(RUNS / "publish_night_hd1910.py"), "--only", "Flamingo",
           "--measured", str(MEASURED), "--skip-existing"]
    if preview is None:
        # nothing to upload as the canonical preview -> the publisher would
        # refuse this family, so there is nothing to do here.
        stamp("no preview clip -- the publisher refuses a family without one")
        return 3
    return run(cmd, RL, timeout=2400)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--timeout", type=float, default=21600.0)
    ap.add_argument("--seconds", type=float, default=120.0,
                    help="how long the sampled measurement runs")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--candidates", default=None,
                    help="comma separated checkpoint iterations to measure")
    args = ap.parse_args(argv)

    candidates = ([int(x) for x in args.candidates.split(",")] if args.candidates
                  else list(CANDIDATES))
    deadline = time.time() + args.timeout

    run_dir = find_run_dir(args.run_dir)
    if not run_dir:
        stamp("no run directory with weights found")
        OUT.write_text(json.dumps({"published": False, "stage": "no-run-dir"},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        return 1
    stamp(f"the v2 run: {run_dir}")

    iteration = wait_for_training(run_dir, deadline)
    if iteration is None:
        stamp("timed out waiting for the training")
        OUT.write_text(json.dumps({"published": False, "stage": "wait"},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        return 1
    stamp(f"the run ended at iteration {iteration}")

    # Measure every candidate that exists, and keep the numbers: the trajectory
    # is the record of what the run did, published or not.
    trajectory: dict = {}
    if TRAJECTORY.is_file():
        try:
            trajectory = json.loads(TRAJECTORY.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            trajectory = {}
    records: list[dict] = []
    for it in sorted(set(candidates + [iteration])):
        if it > iteration:
            continue
        if str(it) in trajectory:
            stamp(f"it {it}: already measured")
            record = trajectory[str(it)]
            records.append(record)
            continue
        record = measure(run_dir, it, args.seconds)
        if not record:
            continue
        trajectory[str(it)] = record
        TRAJECTORY.write_text(json.dumps(trajectory, ensure_ascii=False, indent=2),
                              encoding="utf-8")
        records.append(record)

    if not records:
        stamp("nothing could be measured")
        OUT.write_text(json.dumps({"published": False, "stage": "measure"},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        return 1

    v1 = load_v1()
    scored: list[tuple[int, dict, list[str], list[str]]] = []
    for record in records:
        ok, reasons = gate(record)
        cmp_ok, cmp_problems = compare_with_v1(record, v1)
        stamp(f"it {record.get('iteration')}: gate {'PASS' if ok else 'FAIL'}"
              + ("" if ok else " (" + "; ".join(reasons) + ")")
              + f" · vs v1 {'PASS' if cmp_ok else 'FAIL'}"
              + ("" if cmp_ok else " (" + "; ".join(cmp_problems) + ")"))
        scored.append((record.get("iteration"), record, reasons, cmp_problems))

    passing = [s for s in scored if not s[2] and not s[3]]
    if not passing:
        stamp("no checkpoint stands on one foot on both sides -- nothing is published")
        OUT.write_text(json.dumps(
            {"published": False, "stage": "gate",
             "candidates": [{"iteration": s[0], "gate": s[2], "vs_v1": s[3]} for s in scored],
             "why": "no candidate passes the gate"},
            ensure_ascii=False, indent=2), encoding="utf-8")
        return 2

    # The best of the passing ones: the weakest side first, because that is the
    # side the whole exercise is about, then the good side, then how well the
    # stance is held.
    def rank(item):
        _, record, _, _ = item
        sides = sides_of(record)
        means = sorted((row.get("mean_swing_clearance_mm") or 0.0) for row in sides.values())
        return (means[0] if means else 0.0,
                means[-1] if means else 0.0,
                record.get("correct_single_support_pct") or 0.0)

    passing.sort(key=rank, reverse=True)
    chosen_it, chosen, _, _ = passing[0]
    stamp(f"chosen: iteration {chosen_it}")

    write_measured(chosen, v1)
    stage_dir = stage(run_dir, chosen_it, Path(chosen["onnx"]))
    preview = render_preview(Path(chosen["onnx"]), chosen_it)

    if not args.publish:
        stamp("--publish not given: stopping after the measurement")
        OUT.write_text(json.dumps({"published": False, "stage": "measured",
                                   "chosen": chosen_it, "measured": str(MEASURED)},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    code = publish(stage_dir, preview)
    OUT.write_text(json.dumps({"published": code == 0, "stage": "published", "exit": code,
                               "chosen": chosen_it, "measured": str(MEASURED),
                               "preview": str(preview) if preview else None},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    stamp(f"publish exit {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
