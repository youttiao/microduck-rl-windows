import numpy as np, pathlib, mujoco
root = pathlib.Path(r"D:\duck\repos\microduck_rl\src\mjlab_microduck\robot\microduck")
m = mujoco.MjModel.from_xml_path(str(root/"robot_allcollisions.xml"))
d = mujoco.MjData(m)
hinge = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), int(m.jnt_qposadr[j]))
         for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
servo = [(n,a) for n,a in hinge if not n.startswith("passive_")]
print("hinge joints:", [n for n,_ in hinge])
FLAMINGO_POSE = [0.000,0.300,1.200,-0.800,0.800, 0.349,0.350,-1.500,0.000, 0.386,-0.334,0.258,0.005,-0.253]
ORDER = ["left_hip_yaw","left_hip_roll","left_hip_pitch","left_knee","left_ankle",
         "neck_pitch","head_pitch","head_yaw","head_roll",
         "right_hip_yaw","right_hip_roll","right_hip_pitch","right_knee","right_ankle"]
adr = dict(servo)
# free joint
fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
fa = int(m.jnt_qposadr[fj])
roll = np.radians(22.6); pitch = np.radians(-8.9); z = 0.120
def quat(rp):
    r,p = rp
    cr,sr = np.cos(r/2), np.sin(r/2); cp,sp = np.cos(p/2), np.sin(p/2)
    return np.array([cr*cp, sr*sp, sr*cp, cr*sp])  # w,x,y,z
d.qpos[fa:fa+3] = [0,0,z]
d.qpos[fa+3:fa+7] = quat((roll,pitch))
for name, val in zip(ORDER, FLAMINGO_POSE):
    d.qpos[adr[name]] = val
mujoco.mj_forward(m, d)
for s in range(m.nsite):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s)
    if n in ("left_foot","right_foot"):
        print(f"SITE {n}: z={d.site_xpos[s][2]:.4f}  x={d.site_xpos[s][0]:.4f} y={d.site_xpos[s][1]:.4f}")
for g in range(m.ngeom):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    if n in ("left_foot_collision","right_foot_collision"):
        # box half-extents along world axes
        R = d.geom_xmat[g].reshape(3,3)
        low = d.geom_xpos[g][2] - float(np.abs(R[2,:]).dot(m.geom_size[g]))
        print(f"GEOM {n}: center_z={d.geom_xpos[g][2]:.4f} sole_bottom={low:.4f}")
