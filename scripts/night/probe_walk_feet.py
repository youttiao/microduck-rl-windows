import json, numpy as np, pathlib, mujoco
root = pathlib.Path(r"D:\duck\repos\microduck_rl\src\mjlab_microduck\robot\microduck")
m = mujoco.MjModel.from_xml_path(str(root/"robot_walk.xml"))
for g in range(m.ngeom):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    if n and ("foot" in n or "sole" in n):
        bid = int(m.geom_bodyid[g])
        print(n, "| body", bid, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid),
              "| type", int(m.geom_type[g]), "| pos", np.round(m.geom_pos[g],5),
              "| quat", np.round(m.geom_quat[g],4), "| size", np.round(m.geom_size[g],5))
