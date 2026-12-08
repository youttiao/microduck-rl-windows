import numpy as np, onnxruntime as ort
from pathlib import Path
rd = Path(r"D:\duck\repos\microduck_rl\logs\rsl_rl\expressive_cmu43t01walk_hd1910\2026-12-08_00-52-14_expressive_cmu43t01walk_hd1910")
a = rd / "2026-12-08_00-52-14_expressive_cmu43t01walk_hd1910.onnx"
b = Path(r"D:\duck\logs\night\onnx\Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910.onnx")
c = Path(r"D:\duck\repos\microduck_rl\publish-expressive-cmu43t01walk-hd1910\policy.onnx")
rng = np.random.default_rng(0)
obs = rng.normal(size=(1, 61)).astype(np.float32)
outs = {}
for name, p in (("run dir", a), ("queue export", b), ("published", c)):
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    outs[name] = s.run(None, {s.get_inputs()[0].name: obs})[0]
    print(f"{name:13s} {p.name}")
print()
for name, o in outs.items():
    print(f"{name:13s} actions[0,:4] = {o[0,:4]}")
print()
d1 = np.abs(outs["run dir"] - outs["queue export"]).max()
d2 = np.abs(outs["run dir"] - outs["published"]).max()
d3 = np.abs(outs["queue export"] - outs["published"]).max()
print(f"max |run dir - queue export| = {d1:.3e}")
print(f"max |run dir - published|    = {d2:.3e}")
print(f"max |queue export - published| = {d3:.3e}")
print("SAME POLICY" if max(d1, d2, d3) < 1e-5 else "DIFFERENT WEIGHTS")
