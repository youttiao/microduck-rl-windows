#!/usr/bin/env python3
"""Can the RIGHT leg physically reach the mirrored flamingo pose?

The flamingo's LEFT stance is `mirror_pose(FLAMINGO_POSE)`: swap the legs and
negate every leg joint. That is only the mirror of the RIGHT stance if the
MJCF's two legs are exact mirror images — INCLUDING their joint ranges.

If the right leg's range is not the negated left leg's range, the mirrored
pose asks the right leg for angles it cannot take: the position target is
clamped, the foot never reaches the pose, and the reward that wants a 17 cm
clearance fights the reward that wants the pose. The HD-1910 run of
2026-12-08 shows exactly that signature — the swing foot reaches 163 mm when
the LEFT leg swings and only 10.7 mm when the RIGHT leg swings.

This prints, for both legs: the joint range, the pose's target angle, and
whether the target is inside the range. Then it puts the CLAMPED pose into the
model and measures the feet, because a pose that is symmetric on paper and
clipped in the model is exactly the failure we are looking for.

    python check_joint_limits_mirror.py --task Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910
"""
from __future__ import annotations

import argparse
import sys

import mujoco

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

POSE_JOINT_NAMES = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
LEG_JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    args = ap.parse_args(argv)

    from mjlab_microduck.tasks.microduck_flamingo_cycle_env_cfg import (
        FLAMINGO_POSE_LEFT,
        FLAMINGO_POSE_RIGHT,
    )

    cfg = load_env_cfg(args.task, play=False)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)

    model = cfg.scene.entities["robot"].spec_fn().compile()
    data = mujoco.MjData(model)
    by_name = {model.jnt(i).name: i for i in range(model.njnt)}
    sites = {}
    for i in range(model.nsite):
        if model.site(i).name in ("left_foot", "right_foot"):
            sites[model.site(i).name] = i

    print("=== joint ranges (rad) ===")
    ranges: dict[str, tuple[float, float]] = {}
    for name in LEG_JOINTS:
        jid = by_name[name]
        lo, hi = float(model.jnt(jid).range[0]), float(model.jnt(jid).range[1])
        ranges[name] = (lo, hi)
        print(f"  {name:16s} [{lo:+.3f}, {hi:+.3f}]  width {hi - lo:.3f}")

    print("\n=== are the two legs mirrored ranges? ===")
    for lname, rname in zip(LEG_JOINTS[:5], LEG_JOINTS[5:]):
        lo_l, hi_l = ranges[lname]
        lo_r, hi_r = ranges[rname]
        mirrored = (abs(lo_r + hi_l) < 1e-6) and (abs(hi_r + lo_l) < 1e-6)
        same = (abs(lo_r - lo_l) < 1e-6) and (abs(hi_r - hi_l) < 1e-6)
        flag = "MIRRORED" if mirrored else ("IDENTICAL" if same else "neither")
        print(f"  {lname:16s} vs {rname:16s}: {flag}"
              f"   left[{lo_l:+.3f},{hi_l:+.3f}]  right[{lo_r:+.3f},{hi_r:+.3f}]")

    def pose_targets(pose: list) -> dict[str, float]:
        return dict(zip(POSE_JOINT_NAMES, pose))

    right_pose = pose_targets(FLAMINGO_POSE_RIGHT)
    left_pose = pose_targets(FLAMINGO_POSE_LEFT)

    def report(label: str, pose: dict[str, float]) -> dict[str, float]:
        print(f"\n=== {label}: target vs joint range ===")
        clipped = {}
        for name in LEG_JOINTS:
            lo, hi = ranges[name]
            target = pose[name]
            inside = lo - 1e-9 <= target <= hi + 1e-9
            if not inside:
                clipped[name] = target
            margin = min(target - lo, hi - target)
            print(f"  {name:16s} target {target:+.3f}  range [{lo:+.3f},{hi:+.3f}]  "
                  f"{'OK' if inside else 'OUTSIDE'}  margin {margin:+.3f}")
        return clipped

    clip_right = report("RIGHT stance (FLAMINGO_POSE)", right_pose)
    clip_left = report("LEFT stance (mirror_pose)", left_pose)

    def measure(label: str, pose: dict[str, float]) -> dict[str, float]:
        qpos = data.qpos
        qpos[:] = 0.0
        qpos[2] = 0.12
        qpos[3] = 1.0
        for name, angle in pose.items():
            if name not in by_name:
                continue
            lo, hi = ranges.get(name, (-1e9, 1e9))
            qpos[model.jnt(by_name[name]).qposadr[0]] = max(lo, min(hi, angle))
        mujoco.mj_forward(model, data)
        out = {
            "left_foot_z_mm": 1000 * data.site_xpos[sites["left_foot"], 2],
            "right_foot_z_mm": 1000 * data.site_xpos[sites["right_foot"], 2],
        }
        print(f"\n{label} (clamped): left foot {out['left_foot_z_mm']:.1f} mm, "
              f"right foot {out['right_foot_z_mm']:.1f} mm")
        return out

    r = measure("RIGHT stance", right_pose)
    l = measure("LEFT stance", left_pose)

    print("\n=== the swing foot's height, side by side ===")
    print(f"  RIGHT stance: the LEFT foot swings -> {r['left_foot_z_mm']:8.1f} mm")
    print(f"  LEFT  stance: the RIGHT foot swings -> {l['right_foot_z_mm']:8.1f} mm")
    print(f"  difference: {r['left_foot_z_mm'] - l['right_foot_z_mm']:+.1f} mm")
    if clip_left or clip_right:
        print("\n  *** some targets are OUTSIDE the joint range — the pose is not reachable ***")
    else:
        print("\n  every target is inside its joint range")

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
