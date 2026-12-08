import sys
sys.path.insert(0, r"D:\duck\repos\microduck-sim")
from pathlib import Path
from md_sim.policy import PolicySpec
from md_sim.render import _build_model
spec = PolicySpec(policy_id="t", onnx=Path("nope.onnx"), servos="xl330")
model, data, bam_ctrl = _build_model(spec)
print("bam_ctrl type:", type(bam_ctrl))
print("attrs:", [a for a in dir(bam_ctrl) if not a.startswith("__")][:60])
print("has model?", hasattr(bam_ctrl, "model"), "has actuator?", hasattr(bam_ctrl, "actuator"))
m = getattr(bam_ctrl, "model", None)
print("model type:", type(m))
if m is not None:
    print("model attrs:", [a for a in dir(m) if not a.startswith("__")][:40])
    a = getattr(m, "actuator", None)
    print("model.actuator type:", type(a))
    if a is not None:
        print("actuator attrs:", [x for x in dir(a) if not x.startswith("__")][:40])
