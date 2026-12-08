import json, numpy as np, pathlib, mujoco
root = pathlib.Path(r"D:\duck\repos\microduck_rl\src\mjlab_microduck\robot\microduck")
m = mujoco.MjModel.from_xml_path(str(root/"robot_allcollisions.xml"))
for g in range(m.ngeom):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    if n and "foot_collision" in n:
        bid = int(m.geom_bodyid[g])
        print(n, "body", bid, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid),
              "local_pos", m.geom_pos[g], "r", m.geom_size[g].tolist())
