"""MicroDuck environment self-check for macOS (Apple Silicon).

Usage:
    cd <repo>/microduck_rl && uv run --no-sync python -I ../microduck-rl-windows/setup/check_env_mac.py \
        --onnx ../data/hf/microduck-policies/alpha_walking.onnx

Difference from the Windows `check_env.py`: macOS has no NVIDIA GPU, so the
CUDA checks become *informational* rather than failures. What matters here is
that the whole stack imports, that MuJoCo Warp can actually compile and run
its kernels on Warp's CPU backend (the only one Apple's warp wheel ships),
and that the 61 -> 14 ONNX contract holds.

Exit code 0 = everything needed for authoring, testing and ONNX export works.
"""

from __future__ import annotations

import argparse
import os
import sys

FAILURES = []
WARNINGS = []


def ok(msg):
    print(f"  [ OK ] {msg}")


def bad(msg):
    print(f"  [FAIL] {msg}")
    FAILURES.append(msg)


def warn(msg):
    print(f"  [WARN] {msg}")
    WARNINGS.append(msg)


def info(msg):
    print(f"  [ -- ] {msg}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="", help="path to a [1,61] -> [1,14] policy to smoke-test")
    args = ap.parse_args()

    print("=" * 72)
    print("MicroDuck RL environment check (macOS)")
    print("=" * 72)

    # ------------------------------------------------------------ 1. torch
    print("\n1) PyTorch")
    torch = None
    try:
        import torch

        torch = torch
        ok(f"torch {torch.__version__}")
        mps = torch.backends.mps.is_available()
        ok(f"torch.backends.mps.is_available() = {mps}")
        if torch.cuda.is_available():
            warn("CUDA is available -- you are not on a plain Apple Silicon box")
        else:
            info("no CUDA (expected on Apple Silicon) -- the PPO network runs on CPU/MPS")
    except Exception as exc:  # noqa: BLE001
        bad(f"torch import failed: {exc}")

    # ------------------------------------------------------------ 2. warp
    print("\n2) NVIDIA Warp (the layer under MuJoCo Warp)")
    try:
        import warp as wp

        wp.init()
        devs = [str(d) for d in wp.get_devices()]
        ok(f"warp {wp.__version__}")
        ok(f"warp devices: {devs}")
        if any(d.startswith("cuda") for d in devs):
            warn("a CUDA device is present -- but Apple's warp wheel is CPU-only")
        if "cpu" not in devs:
            bad("no CPU device -- MuJoCo Warp has no backend to run on")
        else:
            # The real question: can Warp compile and run a kernel here?
            import numpy as np

            @wp.kernel
            def _probe(a: wp.array(dtype=float), out: wp.array(dtype=float)):
                i = wp.tid()
                out[i] = a[i] * 2.0

            with wp.ScopedDevice("cpu"):
                arr = wp.array(np.arange(4, dtype=np.float32), dtype=float)
                out = wp.zeros(4, dtype=float)
                wp.launch(_probe, dim=4, inputs=[arr], outputs=[out])
                wp.synchronize()
            got = [round(float(v), 3) for v in out.numpy()]
            ok(f"warp CPU kernel ran -> {got}")
            if got != [0.0, 2.0, 4.0, 6.0]:
                bad(f"warp CPU kernel produced wrong values: {got}")
    except Exception as exc:  # noqa: BLE001
        bad(f"warp failed: {exc}")

    # ------------------------------------------------------------ 3. mujoco
    print("\n3) MuJoCo / MuJoCo Warp")
    for mod in ("mujoco", "mujoco_warp"):
        try:
            m = __import__(mod)
            ok(f"{mod} {getattr(m, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            bad(f"{mod} import failed: {exc}")

    # ------------------------------------------- 3b. does the physics run?
    print("\n3b) MuJoCo Warp physics on the CPU backend")
    try:
        import mujoco
        import mujoco_warp as mjwarp
        import warp as wp

        xml = (
            "<mujoco><worldbody>"
            '<geom type="plane" size="5 5 .1"/>'
            '<body pos="0 0 1"><joint name="h" type="hinge" axis="0 1 0"/>'
            '<geom type="sphere" size=".1"/></body>'
            "</worldbody></mujoco>"
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        with wp.ScopedDevice("cpu"):
            wm = mjwarp.put_model(m)
            wd = mjwarp.put_data(m, d)
            mjwarp.step(wm, wd)
            wp.synchronize()
        ok("mjwarp.step() ran on the CPU backend")
    except Exception as exc:  # noqa: BLE001
        bad(f"mjwarp step failed on CPU: {exc}")

    # ------------------------------------------------------------ 4. onnx
    print("\n4) ONNX inference (the deployment path)")
    try:
        import numpy as np
        import onnxruntime as ort

        ok(f"onnxruntime {ort.__version__}")
        providers = ort.get_available_providers()
        ok(f"providers: {providers}")
        onnx_path = args.onnx or ""
        if onnx_path and os.path.exists(onnx_path):
            sess = ort.InferenceSession(onnx_path, providers=providers)
            inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
            ok(f"policy IO: {inp.name}{inp.shape} -> {out.name}{out.shape}")
            res = sess.run(None, {inp.name: np.zeros((1, 61), dtype=np.float32)})[0]
            ok(f"inference ran, output shape = {res.shape}")
            if list(inp.shape) != [1, 61] or list(out.shape) != [1, 14]:
                bad(f"policy violates the [1,61] -> [1,14] contract: {inp.shape} -> {out.shape}")
            if not np.isfinite(res).all():
                bad("policy output contains NaN/Inf")
        else:
            warn(f"missing {onnx_path or '(no --onnx given)'}, skipping the policy inference check")
    except Exception as exc:  # noqa: BLE001
        bad(f"onnxruntime failed: {exc}")

    # ------------------------------------------------------------ 5. tasks
    print("\n5) microduck_rl task registry")
    try:
        import mjlab.tasks  # noqa: F401  -- importing registers the tasks

        from mjlab.tasks.registry import list_tasks

        tasks = sorted(list_tasks())
        duck = [t for t in tasks if "MicroDuck" in t]
        ok(f"{len(tasks)} tasks registered ({len(duck)} MicroDuck)")
        for t in duck:
            print(f"         {t}")
    except Exception as exc:  # noqa: BLE001
        bad(f"task registry read failed: {exc}")
        print("         (an mjlab import error here usually means mujoco/warp are broken)")

    print("\n" + "=" * 72)
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} check(s) FAILED")
        for f in FAILURES:
            print(f"  - {f}")
        print("=" * 72)
        return 1
    print(f"RESULT: all checks passed ({len(WARNINGS)} warning(s))")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
