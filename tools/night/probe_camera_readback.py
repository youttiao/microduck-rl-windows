#!/usr/bin/env python3
"""Can the camera MuJoCo actually rendered with be read back out?

If it can, the website's 3D view takes its default camera from the recording
instead of from a hand-derived copy of MuJoCo's azimuth convention -- which is
worth doing, because getting that convention wrong by ninety degrees is easy and
makes the "same simulation as the clip" claim false.

    python D:\\duck\\share\\tools\\probe_camera_readback.py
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
from md_sim.render import _build_model, _make_camera  # noqa: E402


def main() -> int:
    work = DUCK / "share" / "replay_work" / "expressive-cmu43t01walk"
    spec = load_spec("expressive-cmu43t01walk", work / "policy.onnx", work)
    model, data, _bam = _build_model(spec)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, 360, 480)
    cam = _make_camera("front")

    # The clip's camera follows the duck: only `lookat` changes between frames.
    # If the offset from the lookat is the same for every lookat, one recorded
    # offset reproduces the whole clip's camera.
    for lookat in ([0.0, 0.0, 0.12], [0.1, -0.2, 0.12], [1.5, 0.7, 0.12]):
        cam.lookat[:] = lookat
        renderer.update_scene(data, camera=cam)
        gl = renderer.scene.camera[0]
        offset = np.asarray(gl.pos) - np.asarray(lookat)
        print(f"lookat {lookat} -> pos {np.round(gl.pos, 4)} "
              f"offset {np.round(offset, 4)} forward {np.round(gl.forward, 4)}")

    gl = renderer.scene.camera[0]
    print("frustum top/bottom/near:", round(gl.frustum_top, 5), round(gl.frustum_bottom, 5),
          round(gl.frustum_near, 5))
    fovy = 2 * np.degrees(np.arctan((gl.frustum_top - gl.frustum_bottom) / 2 / gl.frustum_near))
    print("fovy from frustum:", round(float(fovy), 3))
    print("cam.distance:", cam.distance)
    renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
