"""Sign check for the foot heel-up angle used by `mw_anchor_tiptoe`.

The reward computes

    pitch = asin(-(z-component of the foot site's local x-axis in world))

and pays for pitch ~ +0.6 rad (heel up).  The left and right ankles have
DIFFERENT body frames (the XML mirrors them), so the same ankle joint angle
tilts the two soles in opposite directions — the sign has to be measured, not
assumed.

Also prints which world direction the toe points (the duck's nose is at
+0.026 x in the trunk frame, so +x is forward) and how long the sole is.

    python probe_foot_pitch.py
"""

from __future__ import annotations

import re

import mujoco
import numpy as np

from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_ground_pick_spec


def _set_standing(m: mujoco.MjModel, d: mujoco.MjData, ankle: float) -> None:
    """HOME_FRAME pose, with both ankle joints forced to `ankle` rad."""
    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            adr = m.jnt_qposadr[i]
            d.qpos[adr:adr + 3] = (0.0, 0.0, 0.12)
            d.qpos[adr + 3:adr + 7] = (1.0, 0.0, 0.0, 0.0)
            continue
        if name.endswith("_ankle"):
            d.qpos[m.jnt_qposadr[i]] = float(ankle)
            continue
        for pat, val in HOME_FRAME.joint_pos.items():
            if re.fullmatch(pat, name):
                d.qpos[m.jnt_qposadr[i]] = float(val)
                break
    mujoco.mj_forward(m, d)


def _pitch(site_xmat: np.ndarray) -> float:
    """Exactly what the reward computes (numpy mirror of _mw_foot_pitch)."""
    x_axis_z = float(site_xmat[2, 0])
    return float(np.arcsin(np.clip(-x_axis_z, -1.0, 1.0)))


def main() -> None:
    m = get_ground_pick_spec().compile()
    d = mujoco.MjData(m)

    _set_standing(m, d, 0.0)

    # Where does the duck look?
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    Rb = d.xmat[tb].reshape(3, 3)
    print("trunk_base world x-axis:", np.round(Rb[:, 0], 4), " (duck faces +x)")
    print("trunk_base world pos   :", np.round(d.xpos[tb], 4))

    for side in ("left", "right"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"ankle_{side}")
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_collision")
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
        R = d.xmat[bid].reshape(3, 3)
        print(f"\n=== ankle_{side} body axes in world ===")
        print("  x:", np.round(R[:, 0], 4), " y:", np.round(R[:, 1], 4), " z:", np.round(R[:, 2], 4))

        c, h = m.geom_aabb[gid][:3], m.geom_aabb[gid][3:]
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
        Rg = d.geom_xmat[gid].reshape(3, 3)
        world = corners @ Rg.T + d.geom_xpos[gid]
        lo, hi = world.min(axis=0), world.max(axis=0)
        print(f"  sole world x {lo[0]:+.4f}..{hi[0]:+.4f}  (length {hi[0]-lo[0]:.4f} m), "
              f"y {lo[1]:+.4f}..{hi[1]:+.4f}, z {lo[2]:+.4f}..{hi[2]:+.4f}")

    print("\n=== heel-up angle vs ankle joint angle ===")
    for side in ("left", "right"):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
        R = d.site_xmat[sid].reshape(3, 3)
        print(f"  {side}_foot site axes in world: x {np.round(R[:, 0], 4)} "
              f"y {np.round(R[:, 1], 4)} z {np.round(R[:, 2], 4)}")
    print(f"{'ankle':>8} | {'L pitch':>9} {'R pitch':>9} | {'L sole xmin..xmax':>22} | {'R sole xmin..xmax':>22}")
    for a in (-0.8, -0.4, -0.2, 0.0, 0.2, 0.4, 0.8):
        _set_standing(m, d, a)
        row = []
        for side in ("left", "right"):
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
            row.append(_pitch(d.site_xmat[sid].reshape(3, 3)))
        spans = []
        for side in ("left", "right"):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_collision")
            c, h = m.geom_aabb[gid][:3], m.geom_aabb[gid][3:]
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
            Rg = d.geom_xmat[gid].reshape(3, 3)
            w = corners @ Rg.T + d.geom_xpos[gid]
            spans.append(f"{w[:, 0].min():+.4f}..{w[:, 0].max():+.4f}")
        print(f"{a:8.2f} | {row[0]:9.4f} {row[1]:9.4f} | {spans[0]:>22} | {spans[1]:>22}")


if __name__ == "__main__":
    main()
