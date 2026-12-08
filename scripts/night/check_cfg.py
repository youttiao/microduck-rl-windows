import sys
sys.path.insert(0, r"D:\duck\repos\microduck_rl\src")
from mjlab_microduck.tasks.microduck_flamingo_cycle_env_cfg import (
    make_microduck_flamingo_cycle_env_cfg, SWING_CLEAR_TARGET_Z, TOTAL_ITERS)
for hard in (False, True):
    cfg = make_microduck_flamingo_cycle_env_cfg(hard=hard)
    print(f"--- hard={hard} ---")
    for name in ("swing_foot_contact","swing_foot_clear","commanded_support","stance_foot_grounded"):
        t = cfg.rewards[name]
        print(f"  {name}: weight={t.weight} params={ {k:v for k,v in t.params.items() if k in ('lo','hi','target','std')} }")
    st = cfg.curriculum["push_magnitude"].params["push_stages"]
    print("  push stages (iters):", [s["step"]//24 for s in st])
    ip = cfg.curriculum["in_pose_prob"].params["param_stages"]
    print("  in_pose stages (iters):", [(s["step"]//24, s["params"]["in_pose_prob"]) for s in ip])
print("TOTAL_ITERS", TOTAL_ITERS, "target", SWING_CLEAR_TARGET_Z)
