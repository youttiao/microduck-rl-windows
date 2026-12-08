import json, numpy as np, pathlib
d = pathlib.Path(r"D:\duck\repos\microduck-platform\app\static\replay")
scene = json.loads((d/"scene-walk.json").read_text(encoding="utf-8"))
meta  = json.loads((d/"flamingo-cycle-hard.json").read_text(encoding="utf-8"))
bodies = scene["bodies"]
raw = np.fromfile(d/"flamingo-cycle-hard.bin", dtype=np.float32)
poses = raw.reshape(meta["frames"], meta["bodies"], 7)
iL, iR = bodies.index("ankle_left"), bodies.index("ankle_right")
# sole geom offset in the ankle frame
zL, zR = poses[:, iL, 2], poses[:, iR, 2]
print("frames", meta["frames"], "hz", meta["hz"], "dur", meta["duration_s"])
print("command", meta.get("command"))
for f in range(0, meta["frames"], 10):
    print(f"f{f:3d} t={f/meta['hz']:5.2f}s  left_z={zL[f]:.4f}  right_z={zR[f]:.4f}")
both = (zL < 0.02) & (zR < 0.02)
print("frames with BOTH soles below 2cm:", int(both.sum()), "/", meta["frames"])
# find first frame where left sole clears 3cm and stays
lift = np.where(zL > 0.03)[0]
print("first frame left>3cm:", lift[0] if len(lift) else None, "t=", (lift[0]/meta['hz']) if len(lift) else None)
print("min left z", zL.min(), "min right z", zR.min())
