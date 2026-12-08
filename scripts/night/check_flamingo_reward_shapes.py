#!/usr/bin/env python3
"""Check the new flamingo clearance shape and the stricter success term.

Runs on CPU with two environments, so it costs nothing on the training card.
It builds the HD-1910 flamingo task with the NEW defaults (ramp + a real
clearance requirement for the success bonus) and then asks the reward
functions what they say at a few foot heights.

    python check_flamingo_reward_shapes.py --task Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910
"""
from __future__ import annotations

import argparse
import sys

import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    args = ap.parse_args(argv)

    cfg = load_env_cfg(args.task, play=False)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    env.reset()

    left_cfg = SceneEntityCfg("robot", site_names=["left_foot"])
    right_cfg = SceneEntityCfg("robot", site_names=["right_foot"])
    left_cfg.resolve(env.scene)
    right_cfg.resolve(env.scene)
    sensor = "feet_ground_contact"

    target, std = 0.17, 0.05
    print("=== the clearance reward, both shapes, at a few swing-foot heights ===")
    print(f"{'z (mm)':>8} {'gaussian':>12} {'ramp':>8} {'|grad| gauss':>14} {'|grad| ramp':>13}")
    for mm in (2, 5, 10, 20, 40, 80, 120, 160, 170, 200):
        z = mm / 1000.0
        g = float(torch.exp(torch.tensor(-((z - target) / std) ** 2)))
        r = min(max(z / target, 0.0), 1.0)
        gg = abs(-2 * (z - target) / std**2 * g)
        rg = 1.0 / target if 0.0 < z < target else 0.0
        print(f"{mm:>8} {g:>12.6f} {r:>8.3f} {gg:>14.2f} {rg:>13.2f}")

    z = 0.0105
    g = float(torch.exp(torch.tensor(-((z - target) / std) ** 2)))
    gg = abs(-2 * (z - target) / std**2 * g)
    print("\n  at z = 10.5 mm (where the HD-1910 policy is stuck):")
    print(f"    gaussian reward {g:.6f}, |gradient| {gg:.4f} /m")
    print(f"    ramp     reward {z / target:.4f}, |gradient| {1 / target:.2f} /m"
          f"  -> {1 / target / gg:.0f}x more pull")

    print("\n=== the reward terms as the task actually wires them ===")
    clear = cfg.rewards["swing_foot_clear"]
    support = cfg.rewards["commanded_support"]
    print(f"  swing_foot_clear : weight {clear.weight}  params {clear.params}")
    print(f"  commanded_support: weight {support.weight}  params {support.params}")

    print("\n=== the terms run without error on a live env ===")
    flag, side, alpha = microduck_mdp._fl_ctx(env, "twist")
    print(f"  flag {[round(float(v), 2) for v in flag]}"
          f"  side {[round(float(v), 2) for v in side]}"
          f"  alpha {[round(float(v), 2) for v in alpha]}")
    for shape in ("gaussian", "ramp"):
        val = microduck_mdp.fl_swing_foot_clear(
            env, "twist", left_cfg, right_cfg, sensor,
            target=target, std=std, lo=0.25, hi=0.7, shape=shape,
        )
        print(f"  fl_swing_foot_clear(shape={shape:>8}) = "
              f"{[round(float(v), 4) for v in val]}")
    plain = microduck_mdp.fl_single_support_success(env, "twist", sensor)
    gated = microduck_mdp.fl_single_support_success(
        env, "twist", sensor, left_cfg, right_cfg, min_clearance=0.06,
    )
    print(f"  fl_single_support_success (contact only) = "
          f"{[round(float(v), 3) for v in plain]}")
    print(f"  fl_single_support_success (needs 6 cm)   = "
          f"{[round(float(v), 3) for v in gated]}")

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
