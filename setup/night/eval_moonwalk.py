"""Score a moonwalk policy over several seeds: does it actually moonwalk?

One rollout per seed, printing what a human would look for in the video:
how far it travelled backwards, how long the anchor's heel stayed up, how
straight it went, and when (if ever) it fell over.

    python eval_moonwalk.py <policy.onnx> [--seeds 5] [--steps 175]
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_moonwalk_env_cfg import (
    GLIDE_S,
    GLIDE_TRAVEL,
    MW_PERIOD,
    N_GLIDES,
    TRAVEL,
)


def build_env(task: str, device: str, seed: int) -> ManagerBasedRlEnv:
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = 1
    cfg.seed = seed
    cfg.episode_length_s = 1e5
    for k in ("time_out", "fallen_too_long", "fell_over", "out_of_terrain_bounds"):
        cfg.terminations.pop(k, None)
    for k in ("push_robot", "topple_push"):
        cfg.events.pop(k, None)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env.common_step_counter = 10**9
    return env


def rollout(env, sess, in_name, steps: int) -> dict:
    robot = env.scene["robot"]
    ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
    env.reset()
    obs = env.observation_manager.compute(update_history=True)
    p0 = robot.data.root_link_pos_w[0, :2].clone()
    yaw0 = float(microduck_mdp._ex_trunk_rpy(env)[0, 2])
    cy, sy = math.cos(yaw0), math.sin(yaw0)

    fell_t = None
    heel_up_steps = 0
    glide_steps = 0
    fwd_end = 0.0
    lat_max = 0.0
    z_min = 1.0
    for i in range(steps):
        act = sess.run(None, {in_name: obs["actor"].detach().cpu().numpy().astype(np.float32)})[0]
        obs, *_ = env.step(torch.as_tensor(np.asarray(act), dtype=torch.float32))

        cmd = env.command_manager.get_command("twist")[0]
        phi = (math.atan2(float(cmd[1]), float(cmd[0])) / (2 * math.pi)) % 1.0
        p = robot.data.root_link_pos_w[0, :2] - p0
        fwd = float(p[0] * cy + p[1] * sy)
        lat = float(-p[0] * sy + p[1] * cy)
        z = float(robot.data.root_link_pos_w[0, 2])
        rpy = microduck_mdp._ex_trunk_rpy(env)[0]
        q = robot.data.site_quat_w[0, ids, :]
        w, x, y, zq = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        pitch = torch.asin(torch.clamp(-(2.0 * (x * zq - w * y)), -1.0, 1.0))

        if phi < GLIDE_S / MW_PERIOD:
            glide_steps += 1
            k = min(int(phi * MW_PERIOD / (GLIDE_S / N_GLIDES)), N_GLIDES - 1)
            anchor = 0 if k % 2 == 0 else 1
            if abs(math.degrees(float(pitch[anchor]))) > 20.0:
                heel_up_steps += 1
        fwd_end = fwd
        lat_max = max(lat_max, abs(lat))
        z_min = min(z_min, z)
        if fell_t is None and (z < 0.07 or abs(math.degrees(float(rpy[1]))) > 55.0):
            fell_t = (i + 1) * env.step_dt
    return {
        "fwd": fwd_end,
        "lat": lat_max,
        "z_min": z_min,
        "fell": fell_t,
        "heel_frac": (heel_up_steps / glide_steps) if glide_steps else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--task", default="Mjlab-Moonwalk-Flat-MicroDuck")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=175)
    ap.add_argument("--json", default=None, help="write a summary JSON (the publish --eval-json input)")
    args = ap.parse_args()

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    print(f"\n{args.onnx}")
    print(f"  target: {TRAVEL:.3f} m backwards over {GLIDE_S} s, "
          f"{N_GLIDES} glides of {GLIDE_TRAVEL * 2:.3f} m per foot\n")
    print("  seed   fwd(m)   |lat|   z_min   fell@    heel-up %")
    rows = []
    for seed in range(args.seeds):
        env = build_env(args.task, args.device, seed)
        r = rollout(env, sess, in_name, args.steps)
        env.close()
        rows.append(r)
        fell = f"{r['fell']:.2f}s" if r["fell"] is not None else "  none"
        print(f"  {seed:4d}  {r['fwd']:+7.3f}  {r['lat']:6.3f}  {r['z_min']:6.3f}  {fell:>6s}   "
              f"{r['heel_frac'] * 100:5.1f}%")
    n = len(rows)
    print(f"\n  mean  fwd {sum(r['fwd'] for r in rows) / n:+.3f} m   "
          f"heel-up {sum(r['heel_frac'] for r in rows) / n * 100:.1f}%   "
          f"fell on {sum(1 for r in rows if r['fell'] is not None)}/{n} seeds")

    if args.json:
        import json

        report = {
            "fell_over": any(r["fell"] is not None for r in rows),
            "handed_back_at_phi": 0.7,
            "motion_completes_at_phi": 0.7,
            "period_used_s": MW_PERIOD,
            "period_trained_s": MW_PERIOD,
            "seeds_evaluated": n,
            "mean_backward_m": round(sum(r["fwd"] for r in rows) / n, 4),
            "mean_max_lateral_m": round(sum(r["lat"] for r in rows) / n, 4),
            "heel_up_fraction": round(sum(r["heel_frac"] for r in rows) / n, 4),
            "fell_over_seeds": [i for i, r in enumerate(rows) if r["fell"] is not None],
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.json}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
