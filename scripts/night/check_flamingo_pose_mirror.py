#!/usr/bin/env python3
"""Is the flamingo's LEFT stance really the mirror of its RIGHT stance?

`mirror_pose()` mirrors the joint angles: swap the legs and negate every leg
joint. That is right if the MJCF's two legs are exact mirror images. If they
are not, the mirrored pose is a DIFFERENT pose -- and if it does not lift the
foot, then on the left side the reward that asks for a 17 cm clearance and the
reward that asks for that pose pull against each other.

This puts both poses in the model and measures what they actually look like:
how high each foot is, and where the CoM ends up.

    python check_flamingo_pose_mirror.py --task Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910
"""
from __future__ import annotations

import argparse
import sys

import mujoco
import numpy as np

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    args = ap.parse_args(argv)

    from mjlab_microduck.tasks.microduck_flamingo_cycle_env_cfg import (
        FLAMINGO_POSE_LEFT,
        FLAMINGO_POSE_RIGHT,
    )
    from mjlab_microduck.tasks.mdp import _servo_joint_ids

    cfg = load_env_cfg(args.task, play=False)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    asset = env.scene["robot"]

    model = cfg.scene.entities["robot"].spec_fn().compile()
    data = mujoco.MjData(model)
    sites = {}
    for i in range(model.nsite):
        name = model.site(i).name
        if name in ("left_foot", "right_foot"):
            sites[name] = i

    # The pose is written in the 14-servo order (the comment in the task cfg
    # says so): left leg, neck/head, right leg.
    POSE_JOINT_NAMES = [
        "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "neck_pitch", "head_pitch", "head_yaw", "head_roll",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    ]
    by_name = {model.jnt(i).name: i for i in range(model.njnt)}
    missing = [n for n in POSE_JOINT_NAMES if n not in by_name]
    if missing:
        print(f"error: the model has no {missing}")
        env.close()
        return 2
    print("pose order:", ", ".join(POSE_JOINT_NAMES))

    def measure(label: str, pose: list) -> dict:
        qpos = data.qpos
        qpos[:] = 0.0
        # The free joint first: the trunk stands on the floor.
        qpos[2] = 0.12
        qpos[3] = 1.0          # identity quaternion (w, x, y, z)
        for name, angle in zip(POSE_JOINT_NAMES, pose):
            qpos[model.jnt(by_name[name]).qposadr[0]] = angle
        mujoco.mj_forward(model, data)
        out = {
            "left_foot_z_mm": 1000 * data.site_xpos[sites["left_foot"], 2],
            "right_foot_z_mm": 1000 * data.site_xpos[sites["right_foot"], 2],
        }
        com = data.subtree_com[0]
        out["com_x_mm"] = 1000 * com[0]
        out["com_y_mm"] = 1000 * com[1]
        out["com_z_mm"] = 1000 * com[2]
        print(f"\n{label}:")
        for k, v in out.items():
            print(f"  {k:16s} = {v:8.1f}")
        return out

    right = measure("RIGHT stance (FLAMINGO_POSE)", FLAMINGO_POSE_RIGHT)
    left = measure("LEFT stance (mirror_pose(FLAMINGO_POSE))", FLAMINGO_POSE_LEFT)

    print("\n--- the two stances compared ---")
    print(f"  right stance: the swing (left) foot is at {right['left_foot_z_mm']:.1f} mm, "
          f"the stance (right) foot at {right['right_foot_z_mm']:.1f} mm")
    print(f"  left  stance: the swing (right) foot is at {left['right_foot_z_mm']:.1f} mm, "
          f"the stance (left) foot at {left['left_foot_z_mm']:.1f} mm")
    print(f"  lift difference (right stance - left stance): "
          f"{(right['left_foot_z_mm'] - right['right_foot_z_mm']) - (left['right_foot_z_mm'] - left['left_foot_z_mm']):.1f} mm")

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
