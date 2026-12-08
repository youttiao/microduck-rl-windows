"""What attributes does the Feetech actuator actually carry?"""
import sys

sys.path.insert(0, r"D:\duck\repos\microduck-sim")

from pathlib import Path

from md_sim.policy import PolicySpec
from md_sim.render import _build_model

spec = PolicySpec(policy_id="t", onnx=Path("nope.onnx"), servos="hd1910")
model, data, bam_ctrl = _build_model(spec)
act = bam_ctrl.model.actuator
print("actuator type:", type(act).__name__)
print("actuator attrs:", [a for a in dir(act) if not a.startswith("__")])
print("has q_target_smooth:", hasattr(act, "q_target_smooth"))
print("has model:", hasattr(act, "model"))
if hasattr(act, "model"):
    m = act.model
    print("actuator.model type:", type(m).__name__)
    print("actuator.model attrs:", [a for a in dir(m) if not a.startswith("_")][:60])
    print("max_velocity:", getattr(m, "max_velocity", "MISSING"))
print("controller model attrs:", [a for a in dir(bam_ctrl.model) if not a.startswith("_")])
print("controller model.actuator type:", type(bam_ctrl.model.actuator).__name__)
print("qpos_indexes:", getattr(bam_ctrl, "qpos_indexes", None))
print("q_target:", getattr(bam_ctrl, "q_target", None))
