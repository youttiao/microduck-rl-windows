"""Probe: does mjlab offscreen (rgb_array) rendering work on this Windows box?

Runs on CPU so it cannot contend with the night queue's VRAM.
"""

import os
import sys
import traceback

sys.path.insert(0, r"D:\duck\repos\microduck_rl\scripts")

print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"))

import mjlab_microduck.tasks  # noqa: E402,F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (  # noqa: E402
    make_microduck_velstand_env_cfg,
)

cfg = make_microduck_velstand_env_cfg(play=False, rough=False)
cfg.scene.num_envs = 1
cfg.seed = 0
cfg.episode_length_s = 1e5

print("viewer cfg type:", type(cfg.viewer).__name__)

env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode="rgb_array")
print("env built. offline_renderer =", type(env._offline_renderer).__name__)

env.reset()
frame = env.render()
print("frame:", type(frame).__name__, getattr(frame, "shape", None), getattr(frame, "dtype", None))
if frame is not None:
    print("mean pixel:", float(frame.mean()), "min/max:", int(frame.min()), int(frame.max()))
    import mediapy

    out = r"D:\duck\logs\night\probe_frame.png"
    mediapy.write_image(out, frame)
    print("wrote", out, os.path.getsize(out), "bytes")
env.close()
print("PROBE OK")
