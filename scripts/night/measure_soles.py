import json, numpy as np, pathlib
def q2mat(q):
    w,x,y,z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
d = pathlib.Path(r"D:\duck\repos\microduck-platform\app\static\replay")
scene = json.loads((d/"scene-walk.json").read_text(encoding="utf-8"))
meta  = json.loads((d/"flamingo-cycle-hard.json").read_text(encoding="utf-8"))
bodies = scene["bodies"]
raw = np.fromfile(d/"flamingo-cycle-hard.bin", dtype=np.float32)
poses = raw.reshape(meta["frames"], meta["bodies"], 7)
def sole(name):
    g = next(x for x in scene["geoms"] if x["name"] == name)
    bi = g["body"]
    gp = np.array(g["pos"], dtype=np.float64); gq = np.array(g["quat"], dtype=np.float64)
    out = []
    for f in range(poses.shape[0]):
        R = q2mat(poses[f, bi, 3:7])
        out.append(poses[f, bi, :3] + R @ gp)
    return np.array(out)
L = sole("left_foot_collision"); R = sole("right_foot_collision")
print(f"{'t':>6} {'left_sole_z':>12} {'right_sole_z':>13}   state")
for f in range(0, poses.shape[0], 10):
    lz, rz = L[f,2], R[f,2]
    st = "BOTH DOWN" if (lz<0.005 and rz<0.005) else ("left lifted" if lz>0.02 else "right lifted" if rz>0.02 else "one-down")
    print(f"{f/meta['hz']:6.2f} {lz:12.4f} {rz:13.4f}   {st}")
down = (L[:,2] < 0.005) & (R[:,2] < 0.005)
print("frames BOTH soles on ground:", int(down.sum()), "/", poses.shape[0])
print("min left sole z", L[:,2].min(), " min right sole z", R[:,2].min())
