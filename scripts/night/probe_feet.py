import json, numpy as np, pathlib
d = pathlib.Path(r"D:\duck\repos\microduck-platform\app\static\replay")
scene = json.loads((d/"scene-walk.json").read_text(encoding="utf-8"))
bodies = scene["bodies"]
meta = json.loads((d/"flamingo-cycle-hard.json").read_text(encoding="utf-8"))
raw = np.fromfile(d/"flamingo-cycle-hard.bin", dtype=np.float32)
fr, bo = meta["frames"], meta["bodies"]
poses = raw.reshape(fr, bo, 7)
print("bodies:", list(enumerate(bodies)))
# foot geoms
foot_geoms = [(g["name"], g["body"]) for g in scene["geoms"] if "foot" in g["name"].lower()]
print("foot geoms:", foot_geoms)
