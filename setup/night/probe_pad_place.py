"""Put the toe pad where it can actually do its job: a flush ridge ACROSS the toe tip.

The old pad was a capsule with size=[0.003, 0.0148] and a quaternion that left
its axis along the body's y — so it WAS a ridge across the toe, but its
AABB sat 4.3 mm ABOVE the sole's contact plane and its centre 2 mm behind the
tip. Two consequences:
  * it never touched the floor in the flat pose, and it ROTATED UP when the
    heel came up (the foot pivots about the tip, so anything behind the tip
    rises) -> it never gripped either;
  * the moment the duck sagged 4 mm the ridge DID touch, 2 mm behind the tip,
    and with the CoM 3 cm behind that it tipped over backwards instantly.
    That is why the pad run (K) was over in 0.5 s per episode.

This script computes the ankle-frame position for a pad that is
  * centred exactly ON the toe tip (so in the flat pose it touches the floor at
    the same place the sole does -> no change to the stance),
  * flush with the sole's contact plane (so it only ever adds FRICTION),
  * a ridge across the foot, 3 mm thick.

    python probe_pad_place.py
"""

from __future__ import annotations

import re

import mujoco
import numpy as np

from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_ground_pick_spec

TOE_TIP_OFFSET = 0.0307
RADIUS = 0.003
HALF_LEN = 0.014791
QUAT = (0.7071067811865476, -0.7071067811865476, 0.0, 0.0)  # capsule axis -> the body's y


def main() -> int:
    m = get_ground_pick_spec().compile()
    d = mujoco.MjData(m)

    # HOME pose
    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            adr = m.jnt_qposadr[i]
            d.qpos[adr : adr + 3] = (0.0, 0.0, 0.12)
            d.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)
            continue
        for pat, val in HOME_FRAME.joint_pos.items():
            if re.fullmatch(pat, name):
                d.qpos[m.jnt_qposadr[i]] = float(val)
                break
    mujoco.mj_forward(m, d)

    for side in ("left", "right"):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"ankle_{side}")
        spos = np.array(d.site_xpos[sid])
        Rm = np.array(d.site_xmat[sid]).reshape(3, 3)
        axis = Rm[:, 0]
        tip = spos + axis * TOE_TIP_OFFSET

        bpos = np.array(d.xpos[bid])
        R = np.array(d.xmat[bid]).reshape(3, 3)

        # the pad's centre: on the tip, raised by the radius so the ridge's
        # underside is flush with the sole's contact plane
        target = tip + np.array([0.0, 0.0, RADIUS])
        local = R.T @ (target - bpos)

        # the ridge must run ACROSS the foot, i.e. along the site's x axis
        # rotated by 90 deg in the horizontal plane (the ankle body is yawed
        # ~5 deg relative to the foot, so a body-frame axis would be off).
        # The geom's quat is relative to the BODY, so convert to the body frame.
        perp_w = np.cross(axis, np.array([0.0, 0.0, 1.0]))
        perp_w /= np.linalg.norm(perp_w)
        perp_b = R.T @ perp_w
        az = np.array([0.0, 0.0, 1.0])
        q = np.array([1.0 + float(az @ perp_b), *np.cross(az, perp_b)])
        q /= np.linalg.norm(q)

        print(
            f"{side}: tip world {tip.round(4)}  ankle body {bpos.round(4)}\n"
            f"     pad pos (ankle frame) = ({local[0]:+.6f}, {local[1]:+.6f}, {local[2]:+.6f})\n"
            f"     quat = ({q[0]:+.6f}, {q[1]:+.6f}, {q[2]:+.6f}, {q[3]:+.6f})   axis(body) {perp_b.round(4)}"
        )

    # the old values, for the record
    print("\nold: left  (-0.028718, -0.019389, -0.014504) quat (0.999047, -0.043636, 0, 0)")
    print("     right ( 0.028718, -0.019389, -0.014504) quat (0.043636,  0.999047, 0, 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
