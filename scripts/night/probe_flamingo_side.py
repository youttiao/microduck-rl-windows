#!/usr/bin/env python3
"""Watch what a flamingo policy does when the stance side is PINNED.

The task's command always agrees with the spawn: the reset event draws the
side, poses the duck for it, and pins that same side into the command. So a
normal run never asks for a foot the duck is not already in. Pinning the side
is the only way to see whether the policy actually FOLLOWS the command or just
holds the pose it spawned in.

Prints, every N steps: the command slot the policy sees, the alpha, the trunk
roll, and which foot is on the floor.

    python probe_flamingo_side.py --onnx <policy.onnx> --side 1 --seconds 12
"""
from __future__ import annotations

import argparse
import sys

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
        # The robot starts on two feet: the spawn event's in-pose bucket is off,
        # so the policy has to lift a foot from the standing pose -- which is
        # what the real robot asks of it.
        for term in cfg.events.values():
            params = term.params or {}
            if "in_pose_prob" in params:
                params["in_pose_prob"] = 0.0
    return ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)


def load_policy(onnx: str):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return lambda obs: sess.run(None, {name: obs})[0]


def force_side(env, side: float) -> None:
    term = env.command_manager.get_term("twist")
    term._flamingo_prob = 1.0
    original_request = term.request_side

    def request_side(env_ids, requested):
        original_request(env_ids, torch.full_like(requested, side))

    term.request_side = request_side
    original_resample = term._resample_command

    def _resample_command(env_ids):
        original_resample(env_ids)
        term._stance_side[env_ids] = side
        term.vel_command_b[env_ids, 1] = side

    term._resample_command = _resample_command


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--side", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--spawn-standing", action="store_true",
                    help="spawn on two feet (the real robot's starting pose)")
    args = ap.parse_args(argv)

    env = build(args.task, args.device, spawn_standing=args.spawn_standing)
    force_side(env, args.side)
    policy = load_policy(args.onnx)
    term = env.command_manager.get_term("twist")
    sensor = env.scene.sensors.get(SENSOR)

    env.reset()
    obs = env.observation_manager.compute(update_history=True)
    actor = obs["actor"]
    steps = int(args.seconds / env.step_dt)
    print(f"step  cmd[flag,side]  alpha  stance_side  roll(deg)  L/R down  trunk_z")
    for i in range(steps):
        action = policy(actor.detach().cpu().numpy().astype(np.float32))
        action = torch.as_tensor(np.asarray(action), dtype=torch.float32, device=args.device)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        obs, *_ = env.step(action)
        actor = obs["actor"]

        if i % args.every == 0:
            cmd = env.command_manager.get_command("twist")[0]
            alpha = float(term.alpha[0])
            stance = float(term.stance_side[0])
            found = sensor.data.found.reshape(sensor.data.found.shape[0], -1)[:, :2]
            row = found[0].detach().cpu().numpy()
            quat = env.scene["robot"].data.root_link_quat_w[0].cpu().numpy()
            w, x, y, z = quat
            roll = float(np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))))
            trunk_z = float(env.scene["robot"].data.root_link_pos_w[0][2])
            print(f"{i:5d}  [{cmd[0]:.2f},{cmd[1]:+.2f}]      {alpha:.2f}    {stance:+.1f}      "
                  f"{roll:7.1f}   {int(row[0] > 0.5)}/{int(row[1] > 0.5)}     {trunk_z:.3f}")

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
