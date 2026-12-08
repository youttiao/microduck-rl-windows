#!/usr/bin/env python3
"""Smoke-train the CURRENT flamingo reward config (ramp + min_clearance) on the CPU.

The ramp fix landed AFTER tonight's queue smoke test, so nothing has ever run a
full training step with it.  The GPU is busy with the night queue, so this runs
the same 64-env / 5-iteration smoke on the CPU instead:

    python smoke_new_reward.py

Two things are checked afterwards:
  * the exit code (0 = the reward change does not break training);
  * the `Episode_Reward/<penalty>` terms, which must be <= 0 -- a positive
    penalty term means the sign convention is broken.

The log is written UTF-8 (PowerShell's `>` would write UTF-16 on this machine).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

RL = Path("D:/duck/repos/microduck_rl")
TRAIN = RL / ".venv" / "Scripts" / "train.exe"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"
LOG = Path("D:/duck/runs/smoke_new_reward.log")

#: A penalty term must never be positive.  This is the sign convention the
#: training discipline asks for: penalties subtract, they never add.
PENALTY_RE = re.compile(r"Episode_Reward/([A-Za-z0-9_]+)\s*[:=]\s*([-+0-9.eE]+)")

#: The terms whose functions return "<= 0" — the ones the sign convention is
#: about.  The rest are rewards and are positive by design (the flamingo's own
#: `swing_foot_contact` even has a mixed sign: +1 while standing on two feet,
#: -1 on one foot), so calling every `Episode_Reward/*` term a penalty would
#: report a dozen false alarms.
#:
#: `stance_side_tilt` belongs here because its function is "<= 0 -> POSITIVE
#: weight" (see microduck_flamingo_cycle_env_cfg.py).
PENALTY_TERMS = {
    "body_ang_vel",
    "angular_momentum",
    "action_rate_l2",
    "joint_limit_proximity",
    "joint_torque_rate_l2",
    "self_collisions",
    "stance_side_tilt",
}


def check_log(path: Path) -> int:
    """Re-check a saved log.  Returns 0 when every penalty term is <= 0."""
    text = path.read_text(encoding="utf-8", errors="replace")
    last: dict[str, float] = {}
    for name, value in PENALTY_RE.findall(text):
        try:
            last[name] = float(value)
        except ValueError:
            continue
    if not last:
        print("no Episode_Reward terms in the log -- check the log by hand")
        return 0
    bad = []
    print("penalty terms (must be <= 0):")
    for name in sorted(PENALTY_TERMS & set(last)):
        value = last[name]
        flag = "BAD (>0)" if value > 0 else "ok"
        if value > 0:
            bad.append(name)
        print(f"   {name:<40} {value:+.6f}   {flag}")
    rewards = sorted((set(last) - PENALTY_TERMS))
    print("reward terms (sign is by design, not checked):")
    for name in rewards:
        print(f"   {name:<40} {last[name]:+.6f}")
    if bad:
        print(f"\nSOME PENALTY TERMS ARE POSITIVE: {bad}")
        return 1
    print("\nOK: every Episode_Reward/<penalty> term is <= 0")
    return 0


def main() -> int:
    if "--from-log" in sys.argv:
        return check_log(LOG)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    argv = [str(TRAIN), TASK, "--env.scene.num-envs", "64",
            "--agent.max_iterations", "5", "--agent.logger", "tensorboard"]
    print("run: " + " ".join(argv), flush=True)
    done = subprocess.run(argv, cwd=str(RL), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=3600, env=env)
    LOG.write_text((done.stdout or "") + "\n=== STDERR ===\n" + (done.stderr or ""),
                   encoding="utf-8")
    print(f"exit={done.returncode}  log={LOG}", flush=True)
    print("--- tail ---", flush=True)
    for line in (done.stdout or "").strip().splitlines()[-40:]:
        print("   " + line, flush=True)

    if done.returncode != 0:
        print("\nSMOKE FAILED", flush=True)
        return done.returncode

    print("\nSMOKE OK: the reward change trains (exit 0)", flush=True)
    return check_log(LOG)


if __name__ == "__main__":
    sys.exit(main())
