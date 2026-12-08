#!/usr/bin/env python3
"""Drive a flamingo policy through a scripted command and watch its feet.

The task's own command always agrees with the spawn: the reset event draws the
side, poses the duck for it, and pins that same side into the command. So a
normal run never asks for a foot the duck is not already in, and the measured
"correct single support" cannot tell a policy that FOLLOWS the side slot from
one that just holds the pose it woke up in.

This drives the command directly, so any sequence can be tested:

    --script '[{"t":0,"flag":1,"side":1},{"t":6,"flag":0},{"t":9,"flag":1,"side":-1}]'

means: stand on the RIGHT foot from 0 s, stand on both feet at 6 s, stand on
the LEFT foot at 9 s.

    python script_flamingo_command.py --onnx <policy.onnx> --script '[...]'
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

SENSOR = "feet_ground_contact"


def build(task: str, device: str, seed: int = 0, spawn_standing: bool = False):
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = 1
    cfg.seed = seed
    if spawn_standing:
        for term in cfg.events.values():
            params = term.params or {}
            if "in_pose_prob" in params:
                params["in_pose_prob"] = 0.0
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    return env, cfg


def load_policy(onnx: str):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return lambda obs: sess.run(None, {name: obs})[0]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--script", default=None,
                    help='JSON list of {"t": seconds, "flag": 0|1, "side": -1|1}')
    ap.add_argument("--script-file", type=Path, default=None,
                    help="the same JSON, in a file (PowerShell mangles the quotes)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--spawn-standing", action="store_true")
    ap.add_argument("--own-command", action="store_true",
                    help="do not touch the command: let the task's own FlamingoCommand "
                         "drive it (the distribution the policy was trained on)")
    args = ap.parse_args(argv)

    text = args.script if args.script is not None else args.script_file.read_text(encoding="utf-8")
    script = sorted(json.loads(text), key=lambda s: s["t"])
    env, cfg = build(args.task, args.device, spawn_standing=args.spawn_standing)
    policy = load_policy(args.onnx)
    term = env.command_manager.get_term("twist")
    sensor = env.scene.sensors.get(SENSOR)

    # The foot sites, from the task's own model: the contact sensor says whether a
    # foot is on the floor, the site says HOW HIGH it is.
    import mujoco

    model = cfg.scene.entities["robot"].spec_fn().compile()
    data = mujoco.MjData(model)
    site_ids = {}
    for i in range(model.nsite):
        name = model.site(i).name
        if name in ("left_foot", "right_foot"):
            site_ids[name] = i
    hinge_ids = [i for i in range(model.njnt)
                 if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    if len(site_ids) != 2:
        print(f"warning: the model has no foot sites (found {sorted(site_ids)})")

    env.reset()
    obs = env.observation_manager.compute(update_history=True)
    actor = obs["actor"]
    dt = env.step_dt
    steps = int((script[-1]["t"] + 2.0) / dt)

    print(f"step   t     cmd[flag,side]  alpha  roll(deg)  L/R down  site_z L/R (mm)")
    for i in range(steps):
        t = i * dt
        flag, side = 0.0, 0.0
        for seg in script:
            if t >= seg["t"]:
                flag, side = float(seg.get("flag", 0)), float(seg.get("side", 0))
        if not args.own_command:
            # The command buffer is what the observation carries.
            term.vel_command_b[0, 0] = flag
            term.vel_command_b[0, 1] = side
            term._stance_side[0] = side if abs(side) > 0.5 else term._stance_side[0]
        else:
            cmd = env.command_manager.get_command("twist")[0]
            flag, side = float(cmd[0]), float(cmd[1])

        action = policy(actor.detach().cpu().numpy().astype(np.float32))
        action = torch.as_tensor(np.asarray(action), dtype=torch.float32, device=args.device)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        obs, *_ = env.step(action)
        actor = obs["actor"]

        if i % args.every == 0:
            alpha = float(term.alpha[0])
            found = sensor.data.found.reshape(sensor.data.found.shape[0], -1)[:, :2]
            row = found[0].detach().cpu().numpy()
            quat = env.scene["robot"].data.root_link_quat_w[0].cpu().numpy()
            w, x, y, z = quat
            roll = float(np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))))

            robot = env.scene["robot"]
            qpos = data.qpos
            qpos[0:3] = robot.data.root_link_pos_w[0].cpu().numpy()
            qpos[3:7] = robot.data.root_link_quat_w[0].cpu().numpy()
            joints = robot.data.joint_pos[0].cpu().numpy()
            for slot, jid in enumerate(hinge_ids):
                if slot < len(joints):
                    qpos[7 + slot] = joints[slot]
            mujoco.mj_forward(model, data)
            left_z = data.site_xpos[site_ids["left_foot"], 2] if "left_foot" in site_ids else float("nan")
            right_z = data.site_xpos[site_ids["right_foot"], 2] if "right_foot" in site_ids else float("nan")
            print(f"{i:5d} {t:5.2f}  [{flag:.1f},{side:+.1f}]         {alpha:.2f}   "
                  f"{roll:7.1f}   {int(row[0] > 0.5)}/{int(row[1] > 0.5)}     "
                  f"{1000 * left_z:6.1f}/{1000 * right_z:6.1f}")

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
