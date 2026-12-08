import numpy as np, pathlib, mujoco
root = pathlib.Path(r"D:\duck\repos\microduck_rl\src\mjlab_microduck\robot\microduck")
m = mujoco.MjModel.from_xml_path(str(root/"robot_allcollisions.xml"))
for s in range(m.nsite):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s)
    if n and "foot" in n:
        print("site", n, "body", int(m.site_bodyid[s]), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.site_bodyid[s])), "pos", np.round(m.site_pos[s],5))
