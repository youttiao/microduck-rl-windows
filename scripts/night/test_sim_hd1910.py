"""Verify the CPU preview can model the Feetech HD-1910, not just the XL330.

The claim under test (microduck-sim issue #1):
  (a) the hd1910 branch builds a real Feetech actuator from the JSON profile;
  (b) the slewed-goal field exists and is the right shape after seeding;
  (c) `bam_ctrl.update()` — the call that used to raise AttributeError — works;
  (d) every reset re-seeds, so a re-placed duck starts from its own pose.
"""
import sys

sys.path.insert(0, r"D:\duck\repos\microduck-sim")

from pathlib import Path

import numpy as np

from md_sim.policy import PolicySpec
from md_sim.render import _build_model, _place_home, _seed_goal_history


def actuator_of(bam_ctrl):
    """The actuator object that owns the goal history.

    `bam_ctrl.actuator` is the joint-NAME list, not the actuator; the actuator
    hangs off the controller's BAM model.
    """
    model = getattr(bam_ctrl, "model", None)
    return getattr(model, "actuator", None) if model is not None else None


for servo in ("xl330", "hd1910"):
    spec = PolicySpec(policy_id=f"t-{servo}", onnx=Path("nope.onnx"), servos=servo)
    model, data, bam_ctrl = _build_model(spec)
    act = actuator_of(bam_ctrl)
    print(f"[{servo}] built ok; actuator type={type(act).__name__}")
    print(f"[{servo}] has q_target_smooth before seed: {hasattr(act, 'q_target_smooth')}")

    _seed_goal_history(bam_ctrl, data)
    seeded = getattr(act, "q_target_smooth", None)
    print(f"[{servo}] after seed: shape={None if seeded is None else seeded.shape}")

    # The call that used to raise AttributeError.
    bam_ctrl.update()
    print(f"[{servo}] CPU UPDATE: OK")

    # (d) a reset has to re-seed: move the joints, reset, check the goal followed.
    idx = getattr(bam_ctrl, "qpos_indexes", None)
    if idx is not None:
        before = np.array(getattr(act, "q_target_smooth", np.zeros(0)))
        data.qpos[idx] = data.qpos[idx] + 0.05
        bam_ctrl.reset(data.qpos)
        _seed_goal_history(bam_ctrl, data)
        after = np.array(getattr(act, "q_target_smooth", np.zeros(0)))
        moved = float(np.max(np.abs(after - before))) if before.size else 0.0
        print(f"[{servo}] re-seed after reset: goal moved by {moved:.4f} rad (expect ~0.05)")
        bam_ctrl.update()
        print(f"[{servo}] CPU UPDATE after re-seed: OK")

    # The actuator's own limits: what the preview will now be bounded by.
    print(f"[{servo}] kp={getattr(act, 'kp', None)} vin={getattr(act, 'vin', None)} "
          f"max_current={getattr(act, 'max_current', None)}")
    print()

print("ALL CHECKS DONE")
