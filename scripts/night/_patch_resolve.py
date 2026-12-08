import re
p = r"D:\duck\runs\check_flamingo_reward_shapes.py"
s = open(p, encoding="utf-8").read()
s = s.replace(
    '    left_cfg = SceneEntityCfg("robot", site_names=["left_foot"])\n'
    '    right_cfg = SceneEntityCfg("robot", site_names=["right_foot"])\n',
    '    left_cfg = SceneEntityCfg("robot", site_names=["left_foot"])\n'
    '    right_cfg = SceneEntityCfg("robot", site_names=["right_foot"])\n'
    '    left_cfg.resolve(env.scene)\n'
    '    right_cfg.resolve(env.scene)\n',
)
open(p, "w", encoding="utf-8").write(s)
print("patched")
