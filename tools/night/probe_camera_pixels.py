#!/usr/bin/env python3
"""Where does the duck actually land in a rendered frame?

`scene.camera[0].pos` reports the camera 3.4 cm to the -x side of where
`lookat - forward * distance` puts it. Either the renderer really is there, or
that field is not the camera the pixels were drawn with. The feet are bright
orange and nowhere else in the scene, so their centroid answers it.

    python D:\\duck\\share\\tools\\probe_camera_pixels.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DUCK = Path("D:/duck")
SIM = DUCK / "repos" / "microduck-sim"
sys.path.insert(0, str(SIM))

import mujoco  # noqa: E402

from md_sim.policy import load_spec  # noqa: E402
from md_sim.render import _build_model, _make_camera, _place_home  # noqa: E402


def main() -> int:
    work = DUCK / "share" / "replay_work" / "expressive-cmu43t01walk"
    spec = load_spec("expressive-cmu43t01walk", work / "policy.onnx", work)
    model, data, bam = _build_model(spec)
    ip = __import__("md_sim.upstream", fromlist=["infer_policy"]).infer_policy()
    policy = ip.PolicyInference(model=model, data=data, action_scale=1.0, bam_ctrl=bam,
                                new_cmd_obs=True, use_projected_gravity=True,
                                walking_onnx_path=str(work / "policy.onnx"))
    _place_home(model, data, policy, bam)

    renderer = mujoco.Renderer(model, 360, 480)
    cam = _make_camera("front")
    cam.lookat[:] = [0.0, 0.0, 0.12]
    renderer.update_scene(data, camera=cam)
    frame = renderer.render().copy()
    gl = renderer.scene.camera[0]
    print("gl.pos", np.round(gl.pos, 4), "forward", np.round(gl.forward, 4))
    print("frustum_center", np.round(gl.frustum_center, 6),
          "frustum_width", round(gl.frustum_width, 6))

    r, g, b = (frame[..., i].astype(int) for i in range(3))
    orange = (r > 150) & (g > 60) & (g < 170) & (b < 90)
    ys, xs = np.nonzero(orange)
    if len(xs) == 0:
        print("no orange pixels found")
    else:
        print(f"orange pixels: {len(xs)}  x range {xs.min()}-{xs.max()} "
              f"centroid {xs.mean():.1f}  (image centre 240)")
        print(f"trunk xpos {np.round(data.xpos[1], 4)}")

    # The same frame with the camera explicitly where lookat - forward*distance
    # says it should be, for comparison.
    renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
