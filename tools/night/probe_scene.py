"""Measure what a three.js scene export would actually have to ship.

Builds the same scene md_sim renders from and prints the real geometry, so the
export format is designed against numbers instead of against 22 MB of STL files
on disk.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

RL = Path("D:/duck/repos/microduck_rl")
XML = RL / "src/mjlab_microduck/robot/microduck/scene.xml"

model = mujoco.MjModel.from_xml_path(str(XML))

print(f"nbody={model.nbody} njnt={model.njnt} ngeom={model.ngeom} nmesh={model.nmesh}")
print(f"nq={model.nq} nv={model.nv} nu={model.nu}")

verts = int(model.mesh_vert.shape[0])
faces = int(model.mesh_face.shape[0])
print(f"mesh_vert total={verts}  mesh_face total={faces}")
print(f"  as float32 verts + uint32 faces: {(verts*12 + faces*12)/1024:.1f} KB")
print(f"  as float32 verts + uint16 faces: {(verts*12 + faces*6)/1024:.1f} KB")

# Which geoms are meshes, and how many distinct meshes are actually used?
mesh_geoms = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
used = sorted({int(model.geom_dataid[g]) for g in mesh_geoms})
print(f"mesh geoms={len(mesh_geoms)}  distinct meshes used={len(used)} of {model.nmesh}")

# Per-mesh vertex/face counts for the biggest ones.
rows = []
for m in used:
    adr_v = int(model.mesh_vertadr[m])
    num_v = int(model.mesh_vertnum[m])
    adr_f = int(model.mesh_faceadr[m])
    num_f = int(model.mesh_facenum[m])
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, m)
    rows.append((num_v, num_f, name))
rows.sort(reverse=True)
print("biggest meshes (verts, faces, name):")
for num_v, num_f, name in rows[:12]:
    print(f"  {num_v:6d} {num_f:6d}  {name}")
print(f"total over used meshes: verts={sum(r[0] for r in rows)} faces={sum(r[1] for r in rows)}")

# The kinematic tree we would have to replay.
print("\nbodies:")
for b in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
    parent = int(model.body_parentid[b])
    pname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent) if parent >= 0 else "-"
    print(f"  {b:3d} {name!s:28s} parent={pname!s:24s} pos={np.round(model.body_pos[b], 4)}")

print("\njoints:")
for j in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    body = int(model.jnt_bodyid[j])
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)
    jtype = int(model.jnt_type[j])
    print(f"  {j:3d} {name!s:28s} body={bname!s:22s} type={jtype} "
          f"qposadr={int(model.jnt_qposadr[j])} axis={np.round(model.jnt_axis[j], 3)}")

# Non-mesh geoms worth drawing (the floor, any primitives).
print("\nnon-mesh geoms:")
for g in range(model.ngeom):
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        continue
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g]))
    print(f"  {g:3d} type={int(model.geom_type[g])} name={name!s:20s} body={bname!s:20s} "
          f"size={np.round(model.geom_size[g], 4)} rgba={np.round(model.geom_rgba[g], 3)}")

print(f"\nmesh material rgba sample: {np.round(model.geom_rgba[mesh_geoms[0]], 3)}")
print("mesh geom rgba unique count:", len({tuple(np.round(model.geom_rgba[g], 3)) for g in mesh_geoms}))
