#!/usr/bin/env python3
"""Measure a flamingo policy on ONE side at a time.

The combined "correct single support" number hides a policy that only learned
one side: it stands on the left whenever the command says right, and the
average still looks good. The task's command only re-draws the side when the
previous command was STAND, so a 20 s run may not ask for both sides at all.

This forces the command: the flag is always 1 (stand on one foot) and the
stance side is pinned to +1 (the RIGHT foot stays down) or -1 (the LEFT foot
stays down), then measures the same thing the main script measures -- from the
contact sensor, with the episode's own terminations, so a fall ends the episode
instead of leaving the duck lying on the floor for the rest of the run.

    python measure_flamingo_sides.py --task Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910 \\
        --onnx <policy.onnx> [--seconds 20]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

SENSOR = "feet_ground_contact"
TILT_LIMIT_DEG = 70.0


def build(task: str, device: str, seed: int = 0):
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = 1
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    return env


def load_policy(onnx: str):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return lambda obs: sess.run(None, {name: obs})[0]


def force_side(env, side: float) -> None:
    """Pin the command: always stand on one foot, on THIS side."""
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


def run(env, policy, device: str, steps: int) -> dict:
    env.reset()
    obs = env.observation_manager.compute(update_history=True)
    actor = obs["actor"]
    sensor = env.scene.sensors.get(SENSOR)

    contacts: list[tuple[bool, bool]] = []
    tilts: list[float] = []
    falls = 0
    for _ in range(steps):
        action = policy(actor.detach().cpu().numpy().astype(np.float32))
        action = torch.as_tensor(np.asarray(action), dtype=torch.float32, device=device)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        obs, *_ = env.step(action)
        actor = obs["actor"]

        found = sensor.data.found.reshape(sensor.data.found.shape[0], -1)[:, :2]
        row = found[0].detach().cpu().numpy()
        contacts.append((bool(row[0] > 0.5), bool(row[1] > 0.5)))

        quat = env.scene["robot"].data.root_link_quat_w[0].cpu().numpy()
        w, x, y, z = quat
        up_z = 1.0 - 2.0 * (x * x + y * y)
        tilts.append(float(np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0)))))

    upright = [i for i, t in enumerate(tilts) if t < TILT_LIMIT_DEG]
    correct = wrong = both = neither = 0
    for i in upright:
        left, right = contacts[i]
        stance, swing = (right, left) if SIDE > 0 else (left, right)
        if stance and not swing:
            correct += 1
        elif swing and not stance:
            wrong += 1
        elif stance and swing:
            both += 1
        else:
            neither += 1
    n = max(len(upright), 1)
    return {
        "side": "right_stance" if SIDE > 0 else "left_stance",
        "steps": steps,
        "upright_frames": len(upright),
        "upright_pct": round(100.0 * len(upright) / max(len(tilts), 1), 1),
        "tilt_mean_deg": round(sum(tilts) / max(len(tilts), 1), 1),
        "tilt_max_deg": round(max(tilts), 1),
        "correct_single_support_pct": round(100.0 * correct / n, 1),
        "wrong_foot_down_pct": round(100.0 * wrong / n, 1),
        "both_down_pct": round(100.0 * both / n, 1),
        "neither_pct": round(100.0 * neither / n, 1),
        "left_planted_pct": round(100.0 * sum(c[0] for c in contacts) / len(contacts), 1),
        "right_planted_pct": round(100.0 * sum(c[1] for c in contacts) / len(contacts), 1),
    }


SIDE = 1.0


def main(argv: list[str]) -> int:
    global SIDE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--label", default=None)
    args = ap.parse_args(argv)

    out = []
    for side in (1.0, -1.0):
        SIDE = side
        env = build(args.task, args.device)
        force_side(env, side)
        policy = load_policy(args.onnx)
        steps = int(args.seconds / env.step_dt)
        row = run(env, policy, args.device, steps)
        row["label"] = args.label or "flamingo"
        out.append(row)
        print(json.dumps(row, ensure_ascii=False))
        env.close()

    gap = abs(out[0]["correct_single_support_pct"] - out[1]["correct_single_support_pct"])
    print(f"\nside gap: {gap:.1f} points "
          f"(right {out[0]['correct_single_support_pct']}%, left {out[1]['correct_single_support_pct']}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
