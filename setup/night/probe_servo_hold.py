"""Why does the duck topple FORWARD when the servos are just told to hold HOME?

The scripted probe showed the duck face-planting within 1.5 s with zero actions.
Before blaming the moonwalk, look at what the joints actually do: the targets
stay at HOME, so any motion is the servo's own steady-state error.

    python probe_servo_hold.py [--device cpu]
"""

from __future__ import annotations

import argparse
import math

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp

NAMES = ("left_hip_pitch", "left_knee", "left_ankle", "right_hip_pitch", "right_knee", "right_ankle")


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Moonwalk-Flat-MicroDuck")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    env = build_env(args.task, args.device)
    robot = env.scene["robot"]
    ids = [int(robot.find_joints(n)[0][0]) for n in NAMES]

    env.reset()
    print("\n  target (HOME)  :", [f"{v:+.3f}" for v in robot.data.default_joint_pos[0, ids].tolist()])
    print("\n   t     z   pitch   " + "  ".join(f"{n[:9]:>9}" for n in NAMES) + "    com_x  com_z")
    for i in range(int(1.6 / env.step_dt)):
        act = torch.zeros((1, 14), device=env.device)
        env.step(act)
        if i % 12:
            continue
        jp = robot.data.joint_pos[0, ids].tolist()
        rpy = microduck_mdp._ex_trunk_rpy(env)[0]
        com = robot.data.root_com_pos_w[0].tolist()
        print(
            f" {(i + 1) * env.step_dt:4.2f} {float(robot.data.root_link_pos_w[0, 2]):6.3f} "
            f"{math.degrees(float(rpy[1])):+7.1f}  "
            + "  ".join(f"{v:+9.3f}" for v in jp)
            + f"   {com[0]:+.3f} {com[2]:+.3f}"
        )
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
