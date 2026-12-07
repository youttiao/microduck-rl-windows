import sys, traceback

print("=== python ===", sys.version)

print("\n=== 1. warp init ===")
try:
    import warp as wp
    wp.init()
    print("warp version:", wp.__version__)
    for d in wp.get_devices():
        print("   device:", d, "| is_cuda:", d.is_cuda, "| is_cpu:", d.is_cpu, "| arch:", getattr(d, "arch", "?"))
except Exception:
    traceback.print_exc()
    sys.exit(1)

print("\n=== 2. trivial warp kernel on cpu + metal ===")
try:
    import numpy as np

    @wp.kernel
    def add_kernel(a: wp.array(dtype=float), out: wp.array(dtype=float)):
        i = wp.tid()
        out[i] = a[i] * 2.0

    data = np.arange(8, dtype=np.float32)
    for dev in ("cpu", "mps", "cuda:0"):
        try:
            with wp.ScopedDevice(dev):
                arr = wp.array(data, dtype=float)
                out = wp.zeros(8, dtype=float)
                wp.launch(add_kernel, dim=8, inputs=[arr], outputs=[out])
                wp.synchronize()
            print(f"   {dev}: OK ->", out.numpy())
        except Exception as e:
            print(f"   {dev}: FAIL -> {type(e).__name__}: {str(e)[:200]}")
except Exception:
    traceback.print_exc()

print("\n=== 3. mujoco_warp import + put_model/step ===")
try:
    import mujoco
    import mujoco_warp as mjwarp
    print("mujoco:", mujoco.__version__, "| mujoco_warp:", getattr(mjwarp, "__version__", "?"))

    xml = """
    <mujoco>
      <worldbody>
        <geom type="plane" size="5 5 .1"/>
        <body pos="0 0 1">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size=".1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    print("   base mujoco model ok, nq=", m.nq)

    for dev in ("cpu", "mps", "cuda:0"):
        try:
            with wp.ScopedDevice(dev):
                wm = mjwarp.put_model(m)
                wd = mjwarp.put_data(m, d)
                mjwarp.step(wm, wd)
                wp.synchronize()
            print(f"   mjwarp step on {dev}: OK  qpos={wd.qpos.numpy()}")
        except Exception as e:
            print(f"   mjwarp step on {dev}: FAIL -> {type(e).__name__}: {str(e)[:300]}")
except Exception:
    traceback.print_exc()
