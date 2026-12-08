#!/usr/bin/env python3
"""The flamingo finale: wait for the run, measure it, render its preview, publish it.

This is the whole tail of tonight's flamingo job in one place, so it does not
depend on when the conversation is resumed:

1. wait for the queue to export the final ONNX;
2. measure the two stances (scripted command, from the standing pose) — the
   swing foot's height on each side;
3. turn the measurement into a verdict and a publish gate;
4. render the preview clip with the publisher's own renderer, commanded to
   the side that really lifts (twist = [1, +1, 0]);
5. rebuild the publish plan (its status comes from what is on disk);
6. publish to the new Hub repo — a NEW repo, public, never with --force.

Step 3 is the one that matters: the weights that are being published are the
first HD-1910 flamingo anybody sees, and the claim in the repo description has
to be the measurement, not a sentence written before the training ran.  The
gate refuses to publish a policy that falls over, that never lifts a foot, or
that never holds single support.

    python finish_flamingo.py --timeout 9000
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
RL = DUCK / "repos" / "microduck_rl"
SIM = DUCK / "repos" / "microduck-sim"
RL_PY = RL / ".venv" / "Scripts" / "python.exe"
SIM_PY = SIM / ".venv" / "Scripts" / "python.exe"
ONNXDIR = DUCK / "logs" / "night" / "onnx"
VIDEODIR = DUCK / "logs" / "night" / "video"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"
ONNX = ONNXDIR / f"{TASK}.onnx"
PLAN = DUCK / "share" / "night_publish_plan.json"
RESULTS = DUCK / "share" / "night_publish_results.json"
STANCE = DUCK / "runs" / "stance_it4500.json"
VERDICT = DUCK / "runs" / "verdict_it4500.json"
MEASURED = DUCK / "runs" / "flamingo_it4500_measured.json"

#: The publish gate.  A policy that fails any of these is not put on the Hub:
#: a repo carries exactly one policy.onnx and there is no second chance to
#: replace it, so it is better to publish nothing than to publish a duck that
#: falls over or never lifts a foot.
GATE = {
    "max_fall_rate_per_1000": 1.5,   # it does not fall over
    "min_best_mean_clearance_mm": 60,  # on at least one side it really stands on one foot
    "min_correct_single_support_pct": 70,  # and it holds that stance
}

#: The weaker side.  This one does NOT block the publish: it decides how the
#: description reads.  A policy that lifts one foot properly and the other only
#: clears the floor by a centimetre is still better than what is online, but
#: the reader has to be told, because "stand on one foot" is the whole point of
#: the policy and it only does that on one side.
#:
#: The MEAN is the number to look at, not the maximum: the mirrored side of
#: the it800 policy reaches 158 mm now and then and sits at 10 mm the rest of
#: the time, so a maximum would say "it lifts" about a foot that does not.
ADVISORY_WEAKER_SIDE_MM = 25.0

#: Which foot swings in each stance.  `right_stance` = the right foot stays on
#: the ground, so the LEFT foot is the swing foot; `left_stance` is the mirror.
SWING_FOOT = {"right_stance": "left", "left_stance": "right"}


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path, timeout: int = 1800) -> int:
    stamp("run: " + " ".join(str(c) for c in cmd))
    full_env = dict(os.environ)
    full_env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
    try:
        done = subprocess.run([str(c) for c in cmd], cwd=str(cwd), capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env=full_env)
    except subprocess.TimeoutExpired:
        stamp(f"TIMEOUT after {timeout}s")
        return 124
    out = (done.stdout or "").strip().splitlines()
    for line in out[-14:]:
        print("   " + line, flush=True)
    if done.returncode != 0:
        err = (done.stderr or "").strip().splitlines()
        for line in err[-8:]:
            print("   ! " + line, flush=True)
        stamp(f"exit {done.returncode}")
    return done.returncode


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def summarise(stance: dict, verdict: dict, strict_symmetry: bool = False) -> dict:
    """The sides, the numbers, the gate verdict and the description they imply."""
    stats = verdict.get("stats") or stance
    detail = stats.get("swing_foot_detail") or {}
    sides: dict[str, dict] = {}
    for stance_name, swing in detail.items():
        sides[stance_name] = {
            "support_foot": stance_name.replace("_stance", ""),
            "swing_foot": SWING_FOOT.get(stance_name, "?"),
            "frames": swing.get("frames"),
            "mean_swing_clearance_mm": swing.get("mean_swing_clearance_mm"),
            "max_swing_clearance_mm": swing.get("max_swing_clearance_mm"),
            "swing_foot_never_left_ground_pct": swing.get("swing_foot_never_left_ground_pct"),
        }

    def clearance(key: str, side: str) -> float:
        value = (sides.get(side) or {}).get(key)
        return float(value) if isinstance(value, (int, float)) else 0.0

    best_side = max(sides, key=lambda s: clearance("mean_swing_clearance_mm", s), default="")
    worst_side = min(sides, key=lambda s: clearance("mean_swing_clearance_mm", s), default="")
    fall_rate = float(stats.get("fall_rate_per_1000_steps") or 99.0)
    single_support = float(stats.get("correct_single_support_pct") or 0.0)

    reasons: list[str] = []
    if fall_rate > GATE["max_fall_rate_per_1000"]:
        reasons.append(f"falls over ({fall_rate:.1f} per 1000 steps > "
                       f"{GATE['max_fall_rate_per_1000']})")
    if clearance("mean_swing_clearance_mm", best_side) < GATE["min_best_mean_clearance_mm"]:
        reasons.append(f"never really stands on one foot (best side mean "
                       f"{clearance('mean_swing_clearance_mm', best_side):.0f} mm < "
                       f"{GATE['min_best_mean_clearance_mm']} mm)")
    if single_support < GATE["min_correct_single_support_pct"]:
        reasons.append(f"never holds single support ({single_support:.0f}% < "
                       f"{GATE['min_correct_single_support_pct']}%)")

    best_mean = clearance("mean_swing_clearance_mm", best_side)
    worst_mean = clearance("mean_swing_clearance_mm", worst_side)
    worst_max = clearance("max_swing_clearance_mm", worst_side)
    best_support = (sides.get(best_side) or {}).get("support_foot", "?")
    best_swing = (sides.get(best_side) or {}).get("swing_foot", "?")
    worst_support = (sides.get(worst_side) or {}).get("support_foot", "?")

    #: One side works and the other does not.  The gate does not block this by
    #: default -- it is a policy that does what it is named after on one side,
    #: and it is still much better than the version that is online -- but the
    #: description has to say so, in the same sentence as the numbers.
    #:
    #: With `--strict-symmetry` the weaker side becomes a hard floor instead,
    #: and a one-sided policy is not published at all.  That is a product
    #: decision, not a measurement one: "the site prefers a gap over a version
    #: that only half works" is the user's call.
    asymmetric = worst_mean < ADVISORY_WEAKER_SIDE_MM
    if asymmetric and strict_symmetry:
        reasons.append(
            f"only one side stands (weaker side mean {worst_mean:.0f} mm < "
            f"{ADVISORY_WEAKER_SIDE_MM:.0f} mm)")

    description = (
        "Stand on one foot on command and come back to a two-foot stand: "
        "twist = [flag, side, 0]. Trained locally against the Feetech HD-1910 servos "
        "(4500 iterations, 4096 envs). Measured in simulation: with the "
        f"{best_support} foot down the swing ({best_swing}) foot clears the floor by "
        f"~{best_mean / 10:.1f} cm on average; on the mirrored side it only clears it by "
        f"~{worst_mean / 10:.1f} cm."
    )
    if asymmetric:
        description += (
            " This version only stands properly on one side -- with the "
            f"{worst_support} foot down the swing foot stays on the floor."
        )

    return {
        "task": TASK,
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "onnx": str(ONNX),
        "sides": sides,
        "best_side": best_side,
        "worst_side": worst_side,
        "asymmetric": asymmetric,
        "fall_rate_per_1000_steps": fall_rate,
        "correct_single_support_pct": single_support,
        "both_feet_planted_pct": stats.get("both_feet_planted_pct"),
        "gate": {"limits": GATE, "ok": not reasons, "reasons": reasons,
                 "advisory_weaker_side_mm": ADVISORY_WEAKER_SIDE_MM,
                 "weaker_side_mean_clearance_mm": worst_mean,
                 "weaker_side_max_clearance_mm": worst_max},
        "description": description,
        "verdict_checks": verdict.get("checks"),
        "verdict_passed": verdict.get("passed"),
        "stats": stats,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--timeout", type=float, default=9000.0)
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--strict-symmetry", action="store_true",
                    help="refuse to publish a policy that only stands on one side "
                         "(default: publish it, with the asymmetry stated in the "
                         "description)")
    ap.add_argument("--label", default="it4500",
                    help="what this run is called in the measurement files "
                         "(it4500 for the first HD-1910 run, it4500-ramp for the "
                         "one trained with the ramp reward)")
    ap.add_argument("--not-before", type=float, default=0.0,
                    help="epoch seconds: the ONNX must be newer than this, so a "
                         "re-train cannot pick up the previous run's weights")
    args = ap.parse_args(argv)

    stance = DUCK / "runs" / f"stance_{args.label}.json"
    verdict = DUCK / "runs" / f"verdict_{args.label}.json"
    measured_path = DUCK / "runs" / f"flamingo_{args.label}_measured.json"

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        if ONNX.is_file() and ONNX.stat().st_size > 0:
            age = time.time() - ONNX.stat().st_mtime
            if age > 30 and ONNX.stat().st_mtime >= args.not_before:
                stamp(f"the final ONNX is there ({ONNX.stat().st_size} bytes, age {age:.0f}s)")
                break
        time.sleep(30)
    else:
        stamp("timed out waiting for the final ONNX")
        return 1

    # 1. the two stances
    run([RL_PY, DUCK / "runs" / "flamingo_stance_table.py", "--onnx", ONNX,
         "--task", TASK, "--label", args.label, "--json", stance], RL)

    # 2. the full verdict, 120 s of sampled commands
    run([RL_PY, DUCK / "share" / "tools" / "final_flamingo_verdict.py", "--onnx", ONNX,
         "--task", TASK, "--seconds", "120", "--json", verdict], RL)

    # 3. the gate: the measurement decides what the description says and whether
    #    the policy goes on the Hub at all.
    measured = summarise(load(stance), load(verdict), strict_symmetry=args.strict_symmetry)
    measured_path.write_text(json.dumps(measured, ensure_ascii=False, indent=2), encoding="utf-8")
    gate = measured["gate"]
    for name, side in measured["sides"].items():
        stamp(f"{name}: swing {side['swing_foot']} foot · mean {side['mean_swing_clearance_mm']} mm"
              f" · max {side['max_swing_clearance_mm']} mm"
              f" · never off the ground {side['swing_foot_never_left_ground_pct']}%")
    stamp("description: " + measured["description"])
    if gate["ok"]:
        stamp("gate: PASS — publishing")
    else:
        stamp("gate: FAIL — " + "; ".join(gate["reasons"]) + " — NOT publishing")
        print(json.dumps({"published": False, "gate": gate}, ensure_ascii=False, indent=2))
        return 2

    # 4. the preview clip, on the side that really lifts.
    #    Rendered under a name of its own first: the night queue renders the
    #    same two names every 20 minutes, and whichever file is newer wins.
    #    The published repo keeps the clip that was uploaded, so the copy below
    #    (right before the publish) is what ends up on the Hub.
    VIDEODIR.mkdir(parents=True, exist_ok=True)
    own = VIDEODIR / "FlamingoCycleHard-hd1910.mp4"
    clip = VIDEODIR / "FlamingoCycleHard.mp4"
    alias = VIDEODIR / f"{TASK}.mp4"
    if not own.is_file() or own.stat().st_mtime < ONNX.stat().st_mtime:
        code = run([SIM / ".venv" / "Scripts" / "render-policy.exe", "--onnx", ONNX,
                    "--out", own, "--task-id", TASK, "--install-class", "b",
                    "--servos", "hd1910", "--twist", "1,1,0", "--duration-s", "6",
                    "--fps", "25", "--print-json"], SIM, timeout=1800)
        if code != 0:
            stamp("the preview clip failed to render")
    if own.is_file():
        for target in (clip, alias):
            shutil.copyfile(own, target)
        stamp(f"preview: {own} ({own.stat().st_size // 1024} KB)"
              f" -> {clip.name} + {alias.name}")
    else:
        stamp("no preview clip — the publisher will refuse this family")
        return 3

    # 5. the plan
    run([SIM_PY, DUCK / "share" / "tools" / "night_publish_plan.py", "--json", PLAN],
        DUCK / "share" / "tools", timeout=900)

    # 6. publish
    if args.no_publish:
        stamp("--no-publish: stopping here")
        return 0
    decision = DUCK / "runs" / "flamingo_publish_decision.txt"
    if decision.is_file():
        text = decision.read_text(encoding="utf-8", errors="replace").strip()
        if text.lower().startswith("no"):
            stamp(f"the decision file says not to publish ({text})")
            print(json.dumps({"published": False, "reason": "decision file"},
                             ensure_ascii=False, indent=2))
            return 0
    code = run([SIM_PY, DUCK / "runs" / "publish_night_hd1910.py", "--only", "Flamingo",
                "--measured", str(measured_path)], RL, timeout=2400)
    stamp(f"publish exit {code}")
    if RESULTS.is_file():
        rows = json.loads(RESULTS.read_text(encoding="utf-8"))
        for row in rows:
            if "Flamingo" in row.get("task_id", ""):
                print(json.dumps({k: row.get(k) for k in
                                  ("task_id", "repo", "name", "status", "exit", "minutes")},
                                 ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
