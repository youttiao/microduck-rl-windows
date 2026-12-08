"""STATIC geometry of the duck: where is the centre of mass relative to the toes?

The moonwalk pivots about the anchor's toe. The balance condition is
"centre of mass over that toe". This measures the offset DELTA = com_x - toe_x
for the poses the policy has to reach, with NO simulation (pure forward
kinematics), so nothing can fall over and confuse the numbers.

    python probe_geom2.py [--pad]

All overrides are RELATIVE to the home pose (the model's qpos0, overridden by
HOME_FRAME for the joints it lists). Note the ankle's default is 0.453 rad, NOT
0 — the sole is flat there. So "ankle +0.6" means 34 deg of heel-up.
"""

from __future__ import annotations

import argparse
import math
import os
import re

import mujoco
import numpy as np

from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_ground_pick_spec

TOE_TIP_OFFSET = 0.0307


def build_model(pad: bool = False):
    if pad:
        os.environ["MICRODUCK_MOONWALK_TOE_PAD"] = "1"
        from mjlab_microduck.tasks import microduck_moonwalk_env_cfg as mw

        spec = mw._toe_pad_spec()()
    else:
        spec = get_ground_pick_spec()
    return spec.compile()


def home_values(m) -> dict[str, float]:
    """The home joint value of every joint: HOME_FRAME where it lists one, else qpos0."""
    out: dict[str, float] = {}
    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        val = float(m.qpos0[m.jnt_qposadr[i]])
        for pat, v in HOME_FRAME.joint_pos.items():
            if re.fullmatch(pat, name):
                val = float(v)
                break
        out[name] = val
    return out


def set_pose(m, d, overrides: dict[str, float], root=(0.0, 0.0, 0.12)):
    home = home_values(m)
    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            adr = m.jnt_qposadr[i]
            d.qpos[adr : adr + 3] = root
            d.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)
            continue
        val = home.get(name, 0.0) + overrides.get(name, 0.0)
        d.qpos[m.jnt_qposadr[i]] = float(val)
    mujoco.mj_forward(m, d)


def mat_axis_x(m9) -> np.ndarray:
    return np.asarray(m9).reshape(3, 3)[:, 0]


def report(m, d, tag: str) -> None:
    total = 0.0
    acc = np.zeros(3)
    for i in range(m.nbody):
        mass = float(m.body_mass[i])
        if mass <= 0.0:
            continue
        total += mass
        acc += mass * np.array(d.xipos[i])
    com = acc / total
    line = f"  {tag:<26} com_x {com[0]:+.4f}"
    for side in ("left", "right"):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
        spos = np.array(d.site_xpos[sid])
        axis = mat_axis_x(d.site_xmat[sid])
        toe = spos + axis * TOE_TIP_OFFSET
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -(axis[2])))))
        line += (
            f" | {side[0]} toe ({toe[0]:+.4f},{toe[2]:+.4f}) pitch {pitch:+6.1f} "
            f"d(com-toe) {com[0] - toe[0]:+.4f}"
        )
    print(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad", action="store_true")
    args = ap.parse_args()
    m = build_model(pad=args.pad)
    d = mujoco.MjData(m)

    home = home_values(m)
    print("home joint values:", {k: round(v, 4) for k, v in sorted(home.items())})

    print("\n=== HOME ===")
    set_pose(m, d, {})
    report(m, d, "home")

    print("\n=== left ankle heel-up scan (heel up = +) ===")
    for a in (0.3, 0.6, 0.9):
        set_pose(m, d, {"left_ankle": a})
        report(m, d, f"ankle {a:+.2f}")

    print("\n=== left ankle +0.6 + hip pitch scan (left += d, right -= d) ===")
    for h in (-0.6, -0.3, 0.0, 0.3, 0.6):
        set_pose(m, d, {"left_ankle": 0.6, "left_hip_pitch": h, "right_hip_pitch": -h})
        report(m, d, f"hip {h:+.2f}")

    print("\n=== left ankle +0.6 + knee scan (left += d, right -= d) ===")
    for k in (-0.6, -0.3, 0.3, 0.6):
        set_pose(m, d, {"left_ankle": 0.6, "left_knee": k, "right_knee": -k})
        report(m, d, f"knee {k:+.2f}")

    print("\n=== left ankle +0.6 + hip + knee together (hip -0.3, knee -0.3) ===")
    set_pose(m, d, {"left_ankle": 0.6, "left_hip_pitch": -0.3, "right_hip_pitch": 0.3,
                    "left_knee": -0.3, "right_knee": 0.3})
    report(m, d, "hip-0.3 knee-0.3")

    if args.pad:
        print("\n=== toe pad geoms (world AABB at HOME) ===")
        set_pose(m, d, {})
        for side in ("left", "right"):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_toe_pad_collision")
            if gid < 0:
                print(f"  {side}: NO PAD GEOM")
                continue
            R = np.array(d.geom_xmat[gid]).reshape(3, 3)
            axis = R[:, 2]
            c = np.array(d.geom_xpos[gid])
            r = float(m.geom_size[gid][0])
            hl = float(m.geom_size[gid][1])
            lo = c - np.array([r, r, r]) - np.abs(axis) * hl
            hi = c + np.array([r, r, r]) + np.abs(axis) * hl
            print(
                f"  {side}: centre {c.round(4)} radius {r} half_len {hl} axis {axis.round(3)}\n"
                f"        AABB x[{lo[0]:+.4f},{hi[0]:+.4f}] y[{lo[1]:+.4f},{hi[1]:+.4f}] "
                f"z[{lo[2]:+.4f},{hi[2]:+.4f}]   (floor z=0, sole bottom z=0)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
