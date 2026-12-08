import json, numpy as np, pathlib
d = pathlib.Path(r"D:\duck\repos\microduck-platform\app\static\replay")
scene = json.loads((d/"scene-walk.json").read_text(encoding="utf-8"))
bodies = scene["bodies"]
print("bodies:", bodies)
meta = json.loads((d/"flamingo-cycle-hard.json").read_text(encoding="utf-8"))
raw = np.fromfile(d/"flamingo-cycle-hard.bin", dtype=np.float32)
fr, bo = meta["frames"], meta["bodies"]
poses = raw.reshape(fr, bo, 7)
names = {b: i for i, b in enumerate(bodies)}
print("foot-ish bodies:", [b for b in bodies if "foot" in b.lower()])
