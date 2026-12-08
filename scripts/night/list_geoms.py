import json, pathlib
d = pathlib.Path(r"D:\duck\repos\microduck-platform\app\static\replay")
scene = json.loads((d/"scene-walk.json").read_text(encoding="utf-8"))
for g in scene["geoms"]:
    print(g["name"], "| body", g["body"], "| pos", g["pos"])
