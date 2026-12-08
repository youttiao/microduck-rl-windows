"""Can the duck stand on ONE toe at all? (feasibility of the moonwalk's pivot)

The moonwalk pivots about the anchor's toe; the whole motion only works if the
duck can hold that pose. This drives a SCRIPTED pose (the PD controller of the
env holds the joint targets) and watches what the body does:

  * the left ankle on its toe (heel up),
  * the right foot lifted off the floor (hip + knee scan),

and reports the balance number that decides everything:

    delta = com_x - left_toe_x      (the CoM relative to the pivot toe)

delta ~ 0  -> the duck can pivot on that toe
delta < 0  -> the weight is behind the toe: the duck rotates BACKWARDS
delta > 0  -> the weight is in front: the duck face-plants

    python probe_toe_balance.py [--device cpu] [--task ...]
"""

from __future__ import annotations

import argparse
import math

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp

TOE_TIP_OFFSET = 0.0307
HEEL_UP = 0.60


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


def jindex(env, name: str) -> int:
    ids, _ = env.scene["robot"].find_joints(name)
    return int(ids[0])


def toe_positions(robot):
    """World xy of each foot's TOE TIP (the site is 3.07 cm behind it and 5 cm up)."""
    import numpy as np

    ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
    site_pos = robot.data.site_pos_w[0, ids, :].cpu().numpy()
    q = robot.data.site_quat_w[0, ids, :].cpu().numpy()
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    axis = np.stack(
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), axis=-1
    )
    return site_pos + axis * TOE_TIP_OFFSET


def measure(env) -> dict:
    import numpy as np

    robot = env.scene["robot"]
    com = robot.data.root_com_pos_w[0].cpu().numpy()
    tips = toe_positions(robot)
    sensor = env.scene.sensors["feet_ground_contact"]
    fz = (-sensor.data.force[0, :, 2]).cpu().numpy()
    total = float(np.abs(fz).sum()) or 1.0
    share = np.abs(fz) / total
    pitch = microduck_mdp._ex_trunk_rpy(env)[0]
    return {
        "com_x": float(com[0]),
        "com_z": float(com[2]),
        "toeL": tips[0],
        "toeR": tips[1],
        "deltaL": float(com[0] - tips[0][0]),
        "deltaR": float(com[0] - tips[1][0]),
        "shareL": float(share[0]),
        "shareR": float(share[1]),
        "z": float(robot.data.root_link_pos_w[0, 2]),
        "pitch": math.degrees(float(pitch[1])),
    }


def hold(env, seconds, ankle_l=0.0, hip_r=0.0, knee_r=0.0, tag=""):
    robot = env.scene["robot"]
    il = jindex(env, "left_ankle")
    hr = jindex(env, "right_hip_pitch")
    kr = jindex(env, "right_knee")
    env.reset()
    n = int(seconds / env.step_dt)
    for _ in range(n):
        act = torch.zeros((1, 14), device=env.device)
        act[0, il] = ankle_l
        act[0, hr] = hip_r
        act[0, kr] = knee_r
        env.step(act)
    m = measure(env)
    fell = m["z"] < 0.075 or abs(m["pitch"]) > 45.0
    print(
        f"  {tag:<26} z {m['z']:.3f} pitch {m['pitch']:+6.1f}  deltaL {m['deltaL']:+.4f} "
        f"deltaR {m['deltaR']:+.4f}  shareL {m['shareL']:.2f} shareR {m['shareR']:.2f}  "
        f"toeLz {m['toeL'][2]:+.3f} toeRz {m['toeR'][2]:+.3f}  "
        f"{'FELL' if fell else 'held'}"
    )
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Moonwalk-Flat-MicroDuck")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    env = build_env(args.task, args.device)

    print("\n=== A. flat stand (reference) ===")
    hold(env, 1.5, tag="stand")

    print("\n=== B. left heel up, right foot still down ===")
    hold(env, 1.5, ankle_l=HEEL_UP, tag="heel up")

    print("\n=== C. left heel up + right foot lifted (hip scan) ===")
    for hip in (-0.6, -0.3, 0.0, 0.3, 0.6):
        hold(env, 1.5, ankle_l=HEEL_UP, hip_r=hip, tag=f"hipR {hip:+.2f}")

    print("\n=== D. left heel up + right hip/knee combos ===")
    for hip in (-0.3, 0.0, 0.3):
        for knee in (-0.6, -0.3, 0.3, 0.6):
            hold(env, 1.5, ankle_l=HEEL_UP, hip_r=hip, knee_r=knee, tag=f"hipR {hip:+.2f} kneeR {knee:+.2f}")

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
