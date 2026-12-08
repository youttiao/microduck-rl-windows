#!/usr/bin/env python3
"""Is the policy TRYING to lift the right leg, or is it not asking for it?

The HD-1910 flamingo lifts the left foot to 163 mm when the right foot is the
stance one, and only ~5 mm when the left foot is the stance one. The task is
symmetric (the mirrored pose reaches exactly the same 174.6 mm, every joint
target is inside its limit), so the question is whether the POLICY is asking
for the lift:

* if the right leg's joints sit at the mirrored pose's targets while the foot
  stays on the floor, the policy wants it and the physics refuses -> a task
  bug;
* if the right leg sits near HOME, the policy is not asking -> the policy
  found a local optimum and the reward shape is the reason.

This runs the scripted command and prints, at the end of the hold, the 14
joint positions next to the pose the command asks for.

    python probe_leg_effort.py --onnx <policy.onnx> --side -1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    ap.add_argument("--side", type=float, default=-1.0)
    ap.add_argument("--seconds", type=float, default=6.0)
    args = ap.parse_args(argv)

    from mjlab_microduck.tasks.microduck_flamingo_cycle_env_cfg import (
        FLAMINGO_POSE_LEFT,
        FLAMINGO_POSE_RIGHT,
    )

    cfg = load_env_cfg(args.task, play=False)
    cfg.scene.num_envs = 1
    for term in cfg.events.values():
        params = term.params or {}
        if "in_pose_prob" in params:
            params["in_pose_prob"] = 0.0
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    import mujoco

    model = cfg.scene.entities["robot"].spec_fn().compile()
    hinge = [model.jnt(i).name for i in range(model.njnt)
             if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    print("joint order:", ", ".join(hinge))

    env.reset()
    obs = env.observation_manager.compute(update_history=True)
    actor = obs["actor"]
    term = env.command_manager.get_term("twist")
    sensor = env.scene.sensors.get("feet_ground_contact")
    dt = env.step_dt
    steps = int(args.seconds / dt)

    for _ in range(steps):
        term.vel_command_b[0, 0] = 1.0
        term.vel_command_b[0, 1] = args.side
        term._stance_side[0] = args.side
        action = sess.run(None, {iname: actor.detach().cpu().numpy().astype(np.float32)})[0]
        action = torch.as_tensor(np.asarray(action), dtype=torch.float32, device="cpu")
        if action.ndim == 1:
            action = action.unsqueeze(0)
        obs, *_ = env.step(action)
        actor = obs["actor"]

    robot = env.scene["robot"]
    joints = robot.data.joint_pos[0].detach().cpu().numpy()
    found = sensor.data.found.reshape(sensor.data.found.shape[0], -1)[0]
    found = found.detach().cpu().numpy()
    quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
    w, x, y, z = quat
    roll = float(np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))))

    target = dict(zip(
        ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
         "neck_pitch", "head_pitch", "head_yaw", "head_roll",
         "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"],
        (FLAMINGO_POSE_RIGHT if args.side > 0 else FLAMINGO_POSE_LEFT),
    ))

    print(f"\n=== after {args.seconds:.1f} s of side={args.side:+.0f} ===")
    print(f"  trunk roll {roll:+.1f} deg   feet in contact: left {int(found[0] > 0.5)} right {int(found[1] > 0.5)}")
    print(f"\n  {'joint':16s} {'policy':>8s} {'target':>8s} {'delta':>8s}")
    for name, value in zip(hinge, joints):
        t = target.get(name)
        if t is None:
            continue
        print(f"  {name:16s} {value:+8.3f} {t:+8.3f} {value - t:+8.3f}")
    swing = "left" if args.side > 0 else "right"
    idx = [i for i, n in enumerate(hinge) if n.startswith(swing)]
    err = float(np.mean(np.abs([joints[i] - target[hinge[i]] for i in idx])))
    print(f"\n  the swing leg ({swing}) is {err:.3f} rad away from the pose it was asked for")

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
