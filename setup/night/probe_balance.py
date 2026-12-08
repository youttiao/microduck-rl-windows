"""Is the moonwalk's BALANCE reachable? (the question the reward has to encode)

The moonwalk pivots about the anchor's toe. For that pivot to hold, the duck's
centre of mass has to sit over that toe. Measured facts so far:

  * the foot site (ankle axis) is 3.07 cm BEHIND the toe tip, ~5 cm above the floor
  * the CoM stands 0.06 cm ahead of the ankle axis, 14.2 cm up
  * so flat-footed the CoM is 3.0 cm behind the toe; raising the heel rotates the
    foot about the toe and moves the ankle even further back (5.4 cm at 34 deg)

So "CoM over the toe" means the body has to shift ~5 cm FORWARD of the ankle
while standing on one toe. That is a big ask for a 14 cm tall robot. This
probe measures it instead of assuming it:

  * what the CoM-to-toe offset (DELTA) is in each scripted pose
  * how far forward the hips can push the CoM
  * whether the duck can stand on ONE toe at all (the other foot lifted)

    python probe_balance.py [--device cpu] [--task ...]
"""

from __future__ import annotations

import argparse
import math

import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp

TOE_TIP_OFFSET = 0.0307
HEEL_UP = 0.60  # rad of ankle action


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


def jindex(env: ManagerBasedRlEnv, name: str) -> int:
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(name)
    return int(ids[0])


def foot_pitch(robot, ids) -> torch.Tensor:
    q = robot.data.site_quat_w[:, ids, :]
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.asin(torch.clamp(-(2.0 * (x * z - w * y)), -1.0, 1.0))


def toes(robot) -> torch.Tensor:
    ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
    site_pos = robot.data.site_pos_w[:, ids, :]
    q = robot.data.site_quat_w[:, ids, :]
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    axis = torch.stack(
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1
    )
    return site_pos + axis * TOE_TIP_OFFSET


def snapshot(env: ManagerBasedRlEnv, robot, tag: str) -> None:
    """One line: where the CoM is relative to each toe, and who carries the load."""
    com = robot.data.root_com_pos_w[0]
    tp = toes(robot)[0]
    sensor = env.scene.sensors["feet_ground_contact"]
    fz = sensor.data.force[0, :, 2].tolist()
    total = sum(abs(v) for v in fz) or 1.0
    share = [abs(v) / total for v in fz]
    pitch = microduck_mdp._ex_trunk_rpy(env)[0]
    fp = foot_pitch(robot, robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0])[0]
    print(
        f"  {tag:<22} com_x {float(com[0]):+.4f}  toeL {float(tp[0][0]):+.4f}  "
        f"toeR {float(tp[1][0]):+.4f}  dL {float(com[0] - tp[0][0]):+.4f}  "
        f"dR {float(com[0] - tp[1][0]):+.4f}  shareL {share[0]:.2f} shareR {share[1]:.2f}  "
        f"z {float(robot.data.root_link_pos_w[0, 2]):.3f}  pitch {math.degrees(float(pitch[1])):+6.1f}  "
        f"footPitch {math.degrees(float(fp[0])):+6.1f}/{math.degrees(float(fp[1])):+6.1f}"
    )


def hold(
    env: ManagerBasedRlEnv,
    seconds: float = 1.0,
    ankle_l: float = 0.0,
    ankle_r: float = 0.0,
    hip_l: float = 0.0,
    hip_r: float = 0.0,
    knee_l: float = 0.0,
    knee_r: float = 0.0,
    tag: str = "",
    trace: bool = False,
) -> None:
    robot = env.scene["robot"]
    il, ir = jindex(env, "left_ankle"), jindex(env, "right_ankle")
    hl, hr = jindex(env, "left_hip_pitch"), jindex(env, "right_hip_pitch")
    kl, kr = jindex(env, "left_knee"), jindex(env, "right_knee")
    env.reset()
    n = int(seconds / env.step_dt)
    for i in range(n):
        act = torch.zeros((1, 14), device=env.device)
        act[0, il] = ankle_l
        act[0, ir] = ankle_r
        act[0, hl] = hip_l
        act[0, hr] = hip_r
        act[0, kl] = knee_l
        act[0, kr] = knee_r
        env.step(act)
        if trace and i % 25 == 0:
            snapshot(env, robot, f"{tag} t={i * env.step_dt:.2f}")
    snapshot(env, robot, tag or "pose")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Moonwalk-Flat-MicroDuck")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    env = build_env(args.task, args.device)
    robot = env.scene["robot"]

    print("\n=== 1. flat stand ===")
    hold(env, 1.0, tag="stand")

    print("\n=== 2. LEFT heel up (toe pivot), right foot flat ===")
    hold(env, 1.0, ankle_l=HEEL_UP, tag="left heel-up")
    hold(env, 1.0, ankle_l=HEEL_UP, trace=True, tag="left heel-up t")

    print("\n=== 3. heel up + hip lean scan (can the CoM reach the toe?) ===")
    for lean in (-0.6, -0.3, 0.0, 0.3, 0.6):
        hold(env, 1.0, ankle_l=HEEL_UP, hip_l=lean, hip_r=lean, tag=f"lean {lean:+.2f}")

    print("\n=== 4. single toe: left heel up, RIGHT foot lifted ===")
    # lift the right foot with its own hip + knee
    for hip in (-0.6, -0.3, 0.3, 0.6):
        for knee in (0.0, 0.6, -0.6):
            hold(
                env,
                1.5,
                ankle_l=HEEL_UP,
                hip_r=hip,
                knee_r=knee,
                trace=False,
                tag=f"R-lift hip {hip:+.2f} knee {knee:+.2f}",
            )

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
