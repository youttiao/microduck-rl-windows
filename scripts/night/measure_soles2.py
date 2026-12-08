import json, numpy as np, pathlib, mujoco
root = pathlib.Path(r"D:\duck\repos\microduck_rl\src\mjlab_microduck\robot\microduck")
m = mujoco.MjModel.from_xml_path(str(root/"robot_allcollisions.xml"))
info = {}
for g in range(m.ngeom):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    if n in ("left_foot_collision", "right_foot_collision"):
        info[n] = (int(m.geom_bodyid[g]), np.array(m.geom_pos[g]), np.array(m.geom_size[g]))
bodies = json.loads(pathlib.Path(r"D:\duck\repos\microduck-platform\app\static\replay\scene-walk.json").read_text(encoding="utf-8"))["bodies"]
meta  = json.loads(pathlib.Path(r"D:\duck\repos\microduck-platform\app\static\replay\flamingo-cycle-hard.json").read_text(encoding="utf-8"))
poses = np.fromfile(r"D:\duck\repos\microduck-platform\app\static\replay\flamingo-cycle-hard.bin", dtype=np.float32).reshape(meta["frames"], meta["bodies"], 7)

def q2mat(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def sole_bottom(name):
    bid, gp, half = info[name]
    bi = bodies.index(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid))
    out = []
    for f in range(poses.shape[0]):
        R = q2mat(poses[f, bi, 3:7])
        c = poses[f, bi, :3] + R @ gp
        # rigorous lowest point of the box in world z
        low = c[2] - float(np.abs(R[2, :]).dot(half))
        out.append(low)
    return np.array(out)
L, Rr = sole_bottom("left_foot_collision"), sole_bottom("right_foot_collision")
hz = meta["hz"]
print(f"{'t(s)':>6} {'left_sole':>10} {'right_sole':>11}  state")
for f in range(0, poses.shape[0], 8):
    lz, rz = L[f], Rr[f]
    st = "BOTH DOWN" if (lz < 0.005 and rz < 0.005) else ("LEFT lifted" if lz > rz + 0.01 else "RIGHT lifted" if rz > lz + 0.01 else "one down")
    print(f"{f/hz:6.2f} {lz:10.4f} {rz:11.4f}  {st}")
both = (L < 0.005) & (Rr < 0.005)
print("frames BOTH soles on ground:", int(both.sum()), "/", poses.shape[0])
print("min left sole", L.min(), "min right sole", Rr.min())
print("last-frame left", L[-1], "right", Rr[-1])
