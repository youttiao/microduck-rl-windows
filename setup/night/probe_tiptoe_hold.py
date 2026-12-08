"""Can the duck hold a toe-stand at all? (the moonwalk's hard part)

Two runs of PPO refused to lift a heel, so before touching the reward again:
is the posture PHYSICALLY reachable? This drives the ankle joints straight to
their toe-stand positions with a scripted action and reports what the body does,
plus where the centre of mass actually is.

    python probe_tiptoe_hold.py [--task ...] [--device cpu]

Cases:
  stand   all joints at the default pose
  left    left ankle pushed to heel-up 34 deg, right foot flat
  right   mirrored
  both    both heels up
  lean    hip pitch pushed forward (scan), to find how the trunk pitches
  combo   the best lean + a heel-up

The centre of mass decides everything: a toe-stand is only stable if the CoM is
over the toe, which for a short robot with a long foot means a big forward lean.
"""

from __future__ import annotations

import argparse
import math

import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp

HEEL_UP = 0.60  # rad


def build_env(task: str, device: str, seed: int = 0) -> ManagerBasedRlEnv:
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = 1
    cfg.seed = seed
    cfg.episode_length_s = 1e5
    for k in ("time_out", "fallen_too_long", "fell_over", "out_of_terrain_bounds"):
        cfg.terminations.pop(k, None)
    for k in ("push_robot", "topple_push"):
        cfg.events.pop(k, None)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env.common_step_counter = 10**9
    return env


def joint_index(env: ManagerBasedRlEnv, name: str) -> int:
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(name)
    return int(ids[0])


def com() -> tuple[float, float, float]:
    """Centre of mass of the standing duck (the duck faces +x), from the raw model."""
    import re

    import mujoco

    from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_ground_pick_spec

    m = get_ground_pick_spec().compile()
    d = mujoco.MjData(m)
    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            adr = m.jnt_qposadr[i]
            d.qpos[adr:adr + 3] = (0.0, 0.0, 0.12)
            d.qpos[adr + 3:adr + 7] = (1.0, 0.0, 0.0, 0.0)
            continue
        for pat, val in HOME_FRAME.joint_pos.items():
            if re.fullmatch(pat, name):
                d.qpos[m.jnt_qposadr[i]] = float(val)
                break
    mujoco.mj_forward(m, d)
    total = 0.0
    acc = [0.0, 0.0, 0.0]
    for i in range(m.nbody):
        mass = float(m.body_mass[i])
        if mass <= 0.0:
            continue
        total += mass
        for k in range(3):
            acc[k] += mass * float(d.xipos[i][k])
    ankle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ankle_left")
    print(f"\n  total mass {total:.4f} kg")
    print(f"  ankle_left world x {d.xpos[ankle][0]:+.4f}")
    return (acc[0] / total, acc[1] / total, acc[2] / total)


def run(env: ManagerBasedRlEnv, mode: str, seconds: float = 2.0, lean: float = 0.0) -> None:
    robot = env.scene["robot"]
    ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
    li = joint_index(env, "left_ankle")
    ri = joint_index(env, "right_ankle")
    hl = joint_index(env, "left_hip_pitch")
    hr = joint_index(env, "right_hip_pitch")

    env.reset()
    n = int(seconds / env.step_dt)
    print(f"\n--- {mode} (lean {lean:+.2f}) ---")
    print("    t     z   pitch   footL   footR  ankleL  ankleR  contact")
    for i in range(n):
        act = torch.zeros((1, 14), device=env.device)
        act[0, hl] = lean
        act[0, hr] = lean
        if mode in ("left", "combo"):
            act[0, li] = HEEL_UP
        if mode in ("right", "combo"):
            act[0, ri] = -HEEL_UP
        obs, *_ = env.step(act)
        if i % 25:
            continue
        rpy = microduck_mdp._ex_trunk_rpy(env)[0]
        q = robot.data.site_quat_w[0, ids, :]
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        pitch = torch.asin(torch.clamp(-(2.0 * (x * z - w * y)), -1.0, 1.0))
        jp = robot.data.joint_pos[0]
        sensor = env.scene.sensors["feet_ground_contact"]
        found = sensor.data.found[0].tolist()
        fz = sensor.data.force[0, :, 2].tolist()
        print(f"{(i + 1) * env.step_dt:5.2f} {float(robot.data.root_link_pos_w[0, 2]):6.3f} "
              f"{math.degrees(float(rpy[1])):+7.1f} {math.degrees(float(pitch[0])):+7.1f} "
              f"{math.degrees(float(pitch[1])):+7.1f}  {float(jp[li]):+.3f}  {float(jp[ri]):+.3f}  "
              f"{found}  Fz {[round(v, 2) for v in fz]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Moonwalk-Flat-MicroDuck")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    env = build_env(args.task, args.device)

    env.reset()
    cx, cy, cz = com()
    print(f"\ncentre of mass (standing): x {cx:+.4f}  y {cy:+.4f}  z {cz:+.4f}")
    print("  the left toe tip is at x = +0.0307, the ankle axis at x = 0.0000")

    for mode in ("stand", "left", "right", "both"):
        run(env, mode)
    for lean in (-0.6, -0.3, 0.3, 0.6):
        run(env, "stand", seconds=1.0, lean=lean)
    for lean in (-0.6, -0.3, 0.3, 0.6):
        run(env, "left", seconds=1.5, lean=lean)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
