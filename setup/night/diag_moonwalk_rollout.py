"""Diagnostic rollout for a moonwalk policy: what does it actually DO, step by step?

    python diag_moonwalk_rollout.py <policy.onnx> [--task ...] [--seed 0] [--every 12]

Prints, every `--every` control steps (12 = 0.24 s): the phase, which foot the
reward thinks is the anchor, the trunk displacement along / across the start
heading, trunk height and pitch, each foot's heel-up angle and its contact.
`fwd` is NEGATIVE when the duck travels backwards (that is the moonwalk).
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
    ANCHOR_PITCH,
    GLIDE_S,
    GLIDE_TRAVEL,
    MW_PERIOD,
    N_GLIDES,
    _mw_schedule,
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
    env.common_step_counter = 10**9  # every curriculum at its final stage
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--task", default="Mjlab-Moonwalk-Flat-MicroDuck")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=12)
    ap.add_argument("--steps", type=int, default=250)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    env = build_env(args.task, args.device, args.seed)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    env.reset()
    obs = env.observation_manager.compute(update_history=True)
    robot = env.scene["robot"]
    ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
    sensor = env.scene.sensors["feet_ground_contact"]

    p0 = robot.data.root_link_pos_w[0, :2].clone()
    feet0 = robot.data.site_pos_w[0, ids, :2].clone()
    yaw0 = float(microduck_mdp._ex_trunk_rpy(env)[0, 2])
    cy, sy = math.cos(yaw0), math.sin(yaw0)
    neck_ids = robot.find_joints(("neck_pitch", "head_pitch"))[0]
    neck0 = robot.data.default_joint_pos[0, neck_ids].clone()
    print(f"start yaw0={math.degrees(yaw0):+.1f} deg  target heel-up={math.degrees(ANCHOR_PITCH):.0f} deg  "
          f"glide={GLIDE_S}s/{N_GLIDES}  trunk {N_GLIDES * GLIDE_TRAVEL:.3f} m  period={MW_PERIOD}s")
    print("    t    phi  anchor   fwd     lat      z   pitch   footL   footR |  dL/tL  dR/tR  "
          "contact |  neck   g_by   comToe")

    for i in range(args.steps):
        act = sess.run(None, {in_name: obs["actor"].detach().cpu().numpy().astype(np.float32)})[0]
        act = torch.as_tensor(np.asarray(act), dtype=torch.float32)
        obs, *_ = env.step(act)
        if i % args.every:
            continue

        cmd = env.command_manager.get_command("twist")[0]
        phi = (math.atan2(float(cmd[1]), float(cmd[0])) / (2 * math.pi)) % 1.0
        rpy = microduck_mdp._ex_trunk_rpy(env)[0]
        p = robot.data.root_link_pos_w[0, :2] - p0
        fwd = float(p[0] * cy + p[1] * sy)
        lat = float(-p[0] * sy + p[1] * cy)

        q = robot.data.site_quat_w[0, ids, :]
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        pitch = torch.asin(torch.clamp(-(2.0 * (x * z - w * y)), -1.0, 1.0))
        found = sensor.data.found[0].tolist()

        # The schedule the policy is being asked to follow.
        target, mask, in_glide = _mw_schedule(
            env, MW_PERIOD, GLIDE_S, N_GLIDES, GLIDE_TRAVEL, "twist"
        )
        target = target[0]
        mask = mask[0]
        in_glide = float(in_glide[0])
        fp = robot.data.site_pos_w[0, ids, :2] - feet0
        disp = fp[:, 0] * cy + fp[:, 1] * sy

        anchor = "-" if in_glide < 0.5 else ("L" if mask[0] > 0.5 else "R")
        # the neck dive: the head is ~38% of the duck's mass, so a diving neck
        # drags the whole centre of mass forward while the trunk stays level.
        dq = robot.data.joint_pos[0, neck_ids] - neck0
        neck = math.degrees(float(dq[0] + dq[1]))
        # gravity in the trunk's frame: what the `upright` reward actually sees
        g_b = robot.data.gravity_vec_w[0]
        # the balance number: the centre of mass relative to the anchor's toe.
        # The WHOLE duck's CoM (the head is 38% of the mass) — NOT
        # robot.data.root_com_pos_w, which is the trunk_base body's CoM only.
        masses = env.sim.model.body_mass
        xipos = env.sim.data.xipos
        com_v = ((masses[..., None] * xipos).sum(dim=1)
                 / torch.clamp(masses.sum(dim=1, keepdim=True), min=1e-6))[0]
        # the anchor's toe tip in world xy (the site is 3.07 cm behind it)
        sq = robot.data.site_quat_w[0, ids, :]
        sw, sx, sy_, sz = sq[:, 0], sq[:, 1], sq[:, 2], sq[:, 3]
        axis = torch.stack(
            (1.0 - 2.0 * (sy_ * sy_ + sz * sz), 2.0 * (sx * sy_ + sw * sz),
             2.0 * (sx * sz - sw * sy_)), dim=-1
        )
        tips = robot.data.site_pos_w[0, ids, :] + axis * 0.0307
        anchor = 0 if mask[0] > 0.5 else 1
        d = tips[anchor, :2] - torch.tensor([p0[0], p0[1]])
        delta = float((com_v[0] - p0[0]) * cy + (com_v[1] - p0[1]) * sy
                      - (float(d[0]) * cy + float(d[1]) * sy))
        print(f"{(i + 1) * 0.02:5.2f}  {phi:5.3f}    {anchor}   {fwd:+.3f}  {lat:+.3f}  "
              f"{float(robot.data.root_link_pos_w[0, 2]):.3f}  {math.degrees(float(rpy[1])):+6.1f}  "
              f"{math.degrees(float(pitch[0])):+6.1f}  {math.degrees(float(pitch[1])):+6.1f} | "
              f"{float(disp[0]):+.3f}/{float(target[0]):+.3f}  {float(disp[1]):+.3f}/{float(target[1]):+.3f}  "
              f"{found} | {neck:+6.1f} {float(g_b[1]):+.3f}  {delta:+.3f}")

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
