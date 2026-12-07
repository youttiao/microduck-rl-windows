"""MicroDuck physics throughput on the MuJoCo Warp CPU backend (Apple Silicon).

Measures raw physics steps/s for the real MicroDuck MJCF, then converts it into
the numbers that actually matter for PPO:

  env-step   = 4 physics steps (0.02 s env step / 0.005 s physics step)
  iteration = 24 env steps per env  (NUM_STEPS_PER_ENV in mjlab)

Usage:
    cd <repo>/microduck_rl && .venv/bin/python ../microduck-rl-windows/setup/bench_physics.py [nworlds ...]
"""

import sys
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import warp as wp

SCENE = Path(
    "/Users/argo/100-Vibe/microduck/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml"
)
PHYS_DT = 0.005
SUBSTEPS = 4  # 0.02 s env step / 0.005 s physics step


def bench(nworld: int, iters: int = 60, warmup: int = 8) -> dict:
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    m.opt.timestep = PHYS_DT
    d = mujoco.MjData(m)

    # Start from the STAND keyframe: feet planted, contacts active. The default
    # pose leaves the robot floating, which makes the narrowphase/solver far
    # cheaper than in a real training run -- this benchmark has to be
    # contact-rich to be worth anything.
    key_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if key_id < 0:
        key_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "INIT")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key_id)
    stand_key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "STAND") >= 0

    with wp.ScopedDevice("cpu"):
        wm = mjwarp.put_model(m)
        wd = mjwarp.put_data(m, d, nworld=nworld)
        # Settle: a couple of steps so the first timed iterations aren't dominated
        # by solver warm-up.
        for _ in range(warmup):
            mjwarp.step(wm, wd)
        wp.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            mjwarp.step(wm, wd)
        wp.synchronize()
        dt = time.perf_counter() - t0

    phys_steps = iters * nworld
    phys_per_s = phys_steps / dt
    env_steps_per_s = phys_per_s / SUBSTEPS
    # one PPO iteration = 24 env steps per env
    iters_per_s = phys_per_s / (SUBSTEPS * 24)
    return {
        "nworld": nworld,
        "wall_s": dt,
        "phys_steps_per_s": phys_per_s,
        "env_steps_per_s": env_steps_per_s,
        "ppo_iter_per_s": iters_per_s,
        "stand_key": stand_key,
    }


def main() -> int:
    world_counts = [int(a) for a in sys.argv[1:]] or [64, 256, 1024, 4096]
    print("=" * 88)
    print("MicroDuck physics throughput — MuJoCo Warp, CPU backend")
    print(f"scene: {SCENE}")
    print("=" * 88)

    # Warm the Warp kernel cache first so the first row isn't a compile benchmark.
    print("\n(priming the kernel cache — first run compiles every module)")
    t = time.perf_counter()
    bench(8, iters=2, warmup=1)
    print(f"  primed in {time.perf_counter() - t:.1f}s\n")

    hdr = f"{'worlds':>8} {'wall/iters':>11} {'phys steps/s':>14} {'env steps/s':>13} {'PPO iter/s':>12}"
    print(hdr)
    print("-" * len(hdr))
    results = []
    for n in world_counts:
        r = bench(n)
        results.append(r)
        print(
            f"{r['nworld']:>8} {r['wall_s']:>11.3f} {r['phys_steps_per_s']:>14,.0f} "
            f"{r['env_steps_per_s']:>13,.0f} {r['ppo_iter_per_s']:>12,.3f}"
        )

    print("\nWhat one PPO iteration of a 4096-env run costs, extrapolated:")
    best = max(results, key=lambda r: r["env_steps_per_s"])
    for n in world_counts:
        r = next(x for x in results if x["nworld"] == n)
        # 4096 envs, 24 env steps each, at this row's measured env-steps/s
        per_iter = 4096 * 24 / r["env_steps_per_s"]
        print(
            f"  {n:>5} worlds measured ->  4096-env iteration = {per_iter:8.1f} s"
            f"   |  1000 iters = {per_iter * 1000 / 3600:7.1f} h"
            f"   |  6000 iters = {per_iter * 6000 / 3600:7.1f} h"
        )
    print(
        f"\nbest measured: {best['nworld']} worlds at "
        f"{best['env_steps_per_s']:,.0f} env-steps/s"
    )
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
