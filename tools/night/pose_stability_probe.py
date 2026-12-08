"""Is the mirrored flamingo pose a stable equilibrium in the plant?

The right-stance pose is hand-tuned (notes/poses/flamingo_right.json). The
left-stance pose is its mirror, and the mirror was only ever checked
*statically* ("identical 1.20 cm CoM margin on both sides"). Nothing ever
checked the mirror *dynamically*: does the duck actually stay up when it is
put in the mirrored pose and told to hold it?

This probe does exactly that, in both plants:
  * place the duck in the pose (same trunk roll/pitch/height and joint angles
    the spawn event uses),
  * hold it there with the joint-position action that targets that pose,
  * watch the swing foot's height, the trunk's tilt and the trunk's height for
    a few seconds.

If one side's pose collapses while the other holds, the reward is pointing at
an unreachable target on that side - and no amount of reward shaping will
teach it.

    python pose_stability_probe.py [task ...]
"""
from __future__ import annotations

import math
import sys

import numpy as np
import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks.mdp import _servo_joint_ids  # noqa: E402
from mjlab_microduck.tasks.microduck_flamingo_cycle_env_cfg import (  # noqa: E402
    FLAMINGO_BASE_PITCH, FLAMINGO_BASE_ROLL, FLAMINGO_POSE_LEFT,
    FLAMINGO_POSE_RIGHT, FLAMINGO_Z,
)
from mjlab_microduck.tasks.microduck_flamingo_env_cfg import (  # noqa: E402
    FLAMINGO_GRAVITY_B,
)

TASKS = [
    "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910",
    "Mjlab-FlamingoCycleHard-Flat-MicroDuck",
]
CONTROL_STEPS = 140


def quat_from_roll_pitch(roll: float, pitch: float) -> tuple[float, float, float, float]:
    """(w, x, y, z) for a yaw-free roll/pitch, same convention as the spawn."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    return (cr * cp, sr * cp, cr * sp, sr * sp)


def probe(task: str, side: float) -> dict:
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = 1
    cfg.auto_reset = False
    cfg.episode_length_s = 1e5
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    env.common_step_counter = 10 ** 9
    env.reset()

    robot = env.scene["robot"]
    asset = robot
    servo_ids = _servo_joint_ids(env, asset)
    home = asset.data.default_joint_pos[0, servo_ids].cpu().numpy()
    pose = np.array(FLAMINGO_POSE_RIGHT if side > 0 else FLAMINGO_POSE_LEFT,
                    dtype=np.float64)

    # Where does the action manager actually send the joints? The action is the
    # offset from the default pose (scale 1.0), so the pose needs
    # pose - home; if the action is clipped, the pose is NOT reachable.
    raw_action = torch.tensor((pose - home), dtype=torch.float32).unsqueeze(0)
    action_space = env.action_space
    low = getattr(action_space, "low", None)
    high = getattr(action_space, "high", None)
    if low is not None and not torch.is_tensor(low):
        low = torch.as_tensor(np.asarray(low))
    if high is not None and not torch.is_tensor(high):
        high = torch.as_tensor(np.asarray(high))
    low = low.cpu().numpy() if low is not None else None
    high = high.cpu().numpy() if high is not None else None
    clipped = None
    if low is not None:
        clipped = np.clip(raw_action.cpu().numpy()[0], low, high)

    # Place the duck: trunk roll/pitch/height and the joint angles.
    qpos = env.sim.data.qpos
    qpos[0, 2] = FLAMINGO_Z
    w, x, y, z = quat_from_roll_pitch(side * FLAMINGO_BASE_ROLL, FLAMINGO_BASE_PITCH)
    qpos[0, 3:7] = torch.tensor([w, x, y, z], dtype=torch.float32)
    cols = torch.tensor([7 + j for j in servo_ids], device=qpos.device, dtype=torch.long)
    qpos[0, cols] = torch.tensor(pose, dtype=torch.float32)
    env.sim.data.qvel[0, :] = 0.0

    left_cfg = SceneEntityCfg("robot", site_names=["left_foot"])
    left_cfg.resolve(env.scene)
    right_cfg = SceneEntityCfg("robot", site_names=["right_foot"])
    right_cfg.resolve(env.scene)
    sensor = env.scene.sensors.get("feet_ground_contact")

    heights: list[float] = []
    tilts: list[float] = []
    zs: list[float] = []
    contacts: list[tuple[bool, bool]] = []
    gravs: list[float] = []
    step_dt = env.step_dt
    fell_at = None
    for step_i in range(CONTROL_STEPS):
        try:
            env.step(raw_action)
        except RuntimeError:
            # auto_reset is off: a termination (the duck fell over) makes the
            # env refuse to step again until it is reset by hand. That IS the
            # answer for a pose that does not hold.
            fell_at = step_i
            break
        lz = float(asset.data.site_pos_w[0, left_cfg.site_ids[0], 2].item())
        rz = float(asset.data.site_pos_w[0, right_cfg.site_ids[0], 2].item())
        heights.append(lz if side < 0 else rz)   # side>0: right stance -> left foot swings
        quat = asset.data.root_link_quat_w[0].cpu().numpy()
        qw, qx, qy, qz = quat
        up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        tilts.append(float(np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0)))))
        zs.append(float(asset.data.root_link_pos_w[0, 2].item()))
        gravs.append(float(asset.data.projected_gravity_b[0, 1].item()))
        if sensor is not None:
            found = sensor.data.found.reshape(-1)[:2].cpu().numpy()
            contacts.append((bool(found[0] > 0.5), bool(found[1] > 0.5)))
    env.close()
    return {
        "task": task,
        "side": side,
        "fell_at": fell_at,
        "action_clipped": bool(clipped is not None
                               and not np.allclose(clipped, raw_action.cpu().numpy()[0])),
        "max_abs_action": float(np.abs(raw_action.cpu().numpy()[0]).max()),
        "foot_first": heights[0], "foot_max": max(heights), "foot_last": heights[-1],
        "foot_mean_last_half": float(np.mean(heights[len(heights) // 2:])),
        "tilt_first": tilts[0], "tilt_last": tilts[-1],
        "z_first": zs[0], "z_last": zs[-1],
        "gy_first": gravs[0], "gy_last": gravs[-1],
        "target_gy": FLAMINGO_GRAVITY_B[1] * (1 if side > 0 else -1),
        "both_down_pct": 100.0 * sum(1 for c in contacts if c[0] and c[1]) / max(len(contacts), 1),
        "stance_down_pct": 100.0 * sum(
            1 for c in contacts if (c[1] if side > 0 else c[0])) / max(len(contacts), 1),
    }


def main():
    tasks = sys.argv[1:] or TASKS
    for task in tasks:
        print("=" * 78)
        print(task)
        for side, name in ((1.0, "right stance (left foot lifted)"),
                           (-1.0, "left stance (right foot lifted)")):
            try:
                r = probe(task, side)
            except Exception as exc:  # noqa: BLE001
                print(f"  {name}: FAILED {type(exc).__name__}: {exc}")
                continue
            print(f"  {name}")
            print(f"    swing foot z: start {r['foot_first']*1000:6.1f} mm  "
                  f"max {r['foot_max']*1000:6.1f} mm  "
                  f"last-half mean {r['foot_mean_last_half']*1000:6.1f} mm  "
                  f"end {r['foot_last']*1000:6.1f} mm")
            print(f"    fell over:    {r['fell_at'] if r['fell_at'] is not None else 'no'} "
                  f"(step {r['fell_at'] if r['fell_at'] is not None else '-'} of {CONTROL_STEPS})")
            print(f"    trunk tilt:   {r['tilt_first']:5.1f} deg -> {r['tilt_last']:5.1f} deg")
            print(f"    trunk z:      {r['z_first']*1000:6.1f} mm -> {r['z_last']*1000:6.1f} mm")
            print(f"    gravity y:    {r['gy_first']:+.3f} -> {r['gy_last']:+.3f} "
                  f"(pose target {r['target_gy']:+.3f})")
            print(f"    contacts:     stance down {r['stance_down_pct']:.0f}%  "
                  f"both down {r['both_down_pct']:.0f}%")
            print(f"    action:       max |a| {r['max_abs_action']:.3f}  "
                  f"clipped by the action space: {r['action_clipped']}")


if __name__ == "__main__":
    main()
