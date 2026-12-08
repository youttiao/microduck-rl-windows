"""Where is the toe tip of the sole, in the ankle body frame?

For a moonwalk toe pad (the reference design: a 3 mm-radius strip ACROSS each toe
tip, 1.5 mm above the floor with the sole flat, so it touches from ~6 deg of
toe-down). Prints the numbers to hardcode in a `spec_fn` that adds the pad.

The first version of this probe used the geom's local AABB corners. That is wrong
for this model: the sole mesh is a flat plate stored in a rotated frame, so its
axis-aligned box is much bigger than the plate and its "max x" is not the toe.
This version uses the MESH VERTICES, and additionally reports the foot's PIVOT:
the point the foot turns about when the heel lifts, which is where a grippy strip
has to be.

    python probe_sole_geometry.py
"""

from __future__ import annotations

import re

import mujoco
import numpy as np

from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_ground_pick_spec

PAD_RADIUS = 0.003
PAD_CLEARANCE = 0.0015  # gap under the pad when the sole lies flat


def _standing(m: mujoco.MjModel, d: mujoco.MjData) -> None:
    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            adr = m.jnt_qposadr[i]
            d.qpos[adr:adr + 3] = (0.0, 0.0, 0.12)
            d.qpos[adr + 3:adr + 7] = (1.0, 0.0, 0.0, 0.0)
            continue
        for pat, val in HOME_FRAME.joint_pos.items():
            if re.fullmatch(pat, name):
                d.qpos[m.jnt_qposadr[i]] = float(val)
                break
    mujoco.mj_forward(m, d)


def _mesh_world(m: mujoco.MjModel, d: mujoco.MjData, gid: int) -> np.ndarray:
    """Every vertex of the geom's mesh, in world coordinates."""
    mid = m.geom_dataid[gid]
    adr = int(m.mesh_vertadr[mid])
    num = int(m.mesh_vertnum[mid])
    verts = m.mesh_vert[adr:adr + num].reshape(-1, 3)
    R = d.geom_xmat[gid].reshape(3, 3)
    return verts @ R.T + d.geom_xpos[gid]


def main() -> None:
    m = get_ground_pick_spec().compile()
    d = mujoco.MjData(m)
    _standing(m, d)

    for side in ("left", "right"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_collision")
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"ankle_{side}")
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
        assert gid >= 0 and bid >= 0, (gid, bid)

        w = _mesh_world(m, d, gid)
        floor_z = float(w[:, 2].min())
        # The contact band: the vertices that are within a millimetre of the floor.
        band = w[w[:, 2] < floor_z + 0.0015]
        toe_x = float(band[:, 0].max())
        heel_x = float(band[:, 0].min())
        y_mid = 0.5 * (float(band[:, 1].min()) + float(band[:, 1].max()))
        y_half = 0.5 * (float(band[:, 1].max()) - float(band[:, 1].min()))

        print(f"\n=== {side} sole (world, standing, yaw 0) ===")
        print(f"  mesh vertices {len(w)}, lowest z {floor_z:+.4f}")
        print(f"  contact band  x {heel_x:+.4f} .. {toe_x:+.4f}  (length {toe_x - heel_x:.4f} m)"
              f"  y {y_mid - y_half:+.4f} .. {y_mid + y_half:+.4f}  ({2 * y_half:.4f} m wide)")
        toe_y = band[np.argmax(band[:, 0]), 1]
        print(f"  toe tip at x {toe_x:+.4f} (y {toe_y:+.4f})  <- the pivot when the heel lifts")

        # The pad: a capsule lying across the toe tip, its underside PAD_CLEARANCE above
        # the sole's bottom, centred on the toe tip.
        half_len = max(0.002, y_half - PAD_RADIUS)
        p_world = np.array([toe_x - 0.002, y_mid, floor_z + PAD_CLEARANCE + PAD_RADIUS])

        Rb = d.xmat[bid].reshape(3, 3)
        p_body = Rb.T @ (p_world - d.xpos[bid])
        axis_body = Rb.T @ np.array([0.0, 1.0, 0.0])
        quat = np.zeros(4)
        mujoco.mju_quatZ2Vec(quat, axis_body)  # capsule's local z -> across the toe

        print(f"  pad world  pos {np.round(p_world, 4)}")
        print(f"  pad in ankle_{side} frame:")
        print(f"    pos  = ({p_body[0]:.6f}, {p_body[1]:.6f}, {p_body[2]:.6f})")
        print(f"    quat = ({quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f})   # w, x, y, z")
        print(f"    size = ({PAD_RADIUS}, {half_len:.6f})   # capsule radius, half-length")

        # The site the rewards measure: where is it relative to the toe tip?
        Rsite = d.site_xmat[sid].reshape(3, 3)
        site_in_ankle = Rb.T @ (d.site_xpos[sid] - d.xpos[bid])
        toe_in_ankle = Rb.T @ (np.array([toe_x, y_mid, floor_z]) - d.xpos[bid])
        print(f"  site {side}_foot in ankle frame {np.round(site_in_ankle, 4)}")
        print(f"  toe tip in ankle frame      {np.round(toe_in_ankle, 4)}")
        print(f"  site->toe distance {np.linalg.norm(toe_in_ankle - site_in_ankle):.4f} m")


if __name__ == "__main__":
    main()
