"""Check the assumption the three.js export depends on: are `mesh_vert` in the
geom's own frame, already scaled, with no reference-frame offset?

If that is wrong the exported duck is the right shape at the wrong size (STL
files are often in millimetres), and the failure would be silent -- a duck 1000x
too big still renders. So measure it: place the duck at its home pose, put every
mesh vertex in world coordinates the way the export would, and look at the
bounding box. A 25 cm duck standing on the floor has to come out about 0.25 m
tall with its lowest point at z = 0.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

RL = Path("D:/duck/repos/microduck_rl")
XML = RL / "src/mjlab_microduck/robot/microduck/scene.xml"

model = mujoco.MjModel.from_xml_path(str(XML))
data = mujoco.MjData(model)

# Home pose: the trunk where the renderer puts it, every joint at zero.
fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
adr = model.jnt_qposadr[fj]
data.qpos[adr + 0] = 0.0
data.qpos[adr + 1] = 0.0
data.qpos[adr + 2] = 0.125
data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
mujoco.mj_forward(model, data)

print("mesh frame offsets (should be zero / identity if mesh frame == geom frame):")
worst_pos = float(np.abs(model.mesh_pos).max())
print(f"  max |mesh_pos| = {worst_pos:.6g}")
if hasattr(model, "mesh_quat"):
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    print(f"  max |mesh_quat - identity| = {float(np.abs(model.mesh_quat - ident).max()):.6g}")
print(f"  mesh_scale present: {hasattr(model, 'mesh_scale')}")
if hasattr(model, "mesh_scale"):
    print(f"  mesh_scale range: {model.mesh_scale.min():.6g} .. {model.mesh_scale.max():.6g}")

print(f"\ngeom_matid present: {hasattr(model, 'geom_matid')}")

lo = np.array([np.inf] * 3)
hi = np.array([-np.inf] * 3)
per_body: dict[str, tuple[np.ndarray, np.ndarray]] = {}

for g in range(model.ngeom):
    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        continue
    m = int(model.geom_dataid[g])
    vadr, vnum = int(model.mesh_vertadr[m]), int(model.mesh_vertnum[m])
    verts = model.mesh_vert[vadr:vadr + vnum]
    # geom frame -> world, exactly as the export would compose it
    world = (verts @ data.geom_xmat[g].reshape(3, 3).T) + data.geom_xpos[g]
    lo = np.minimum(lo, world.min(axis=0))
    hi = np.maximum(hi, world.max(axis=0))
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g]))
    blo, bhi = per_body.get(bname, (np.array([np.inf] * 3), np.array([-np.inf] * 3)))
    per_body[bname] = (np.minimum(blo, world.min(axis=0)), np.maximum(bhi, world.max(axis=0)))

print(f"\nworld bounding box of every mesh vertex at the home pose:")
print(f"  min {np.round(lo, 4)}")
print(f"  max {np.round(hi, 4)}")
print(f"  height {hi[2] - lo[2]:.4f} m   (a 25 cm duck should be roughly 0.20-0.30)")

print("\nper body (world, home pose):")
for name, (blo, bhi) in sorted(per_body.items()):
    print(f"  {name:22s} min {np.round(blo, 3)}  max {np.round(bhi, 3)}")

# A second pose: rotate one hip and check the leg actually moves with it.
hip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_hip_pitch")
data.qpos[model.jnt_qposadr[hip]] = -0.5
mujoco.mj_forward(model, data)
g = next(i for i in range(model.ngeom)
         if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
         and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])) == "upper_leg_left")
m = int(model.geom_dataid[g])
vadr, vnum = int(model.mesh_vertadr[m]), int(model.mesh_vertnum[m])
world = (model.mesh_vert[vadr:vadr + vnum] @ data.geom_xmat[g].reshape(3, 3).T) + data.geom_xpos[g]
print(f"\nupper_leg_left with left_hip_pitch = -0.5 rad:")
print(f"  min {np.round(world.min(axis=0), 4)}  max {np.round(world.max(axis=0), 4)}")
print("  (it should have swung forward/down, not stayed where it was)")

# And the material each geom actually uses.
if hasattr(model, "geom_matid"):
    from collections import Counter
    counts = Counter(int(model.geom_matid[i]) for i in range(model.ngeom))
    print(f"\ngeom_matid usage: {dict(counts)}")
