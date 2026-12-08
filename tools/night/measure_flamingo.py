#!/usr/bin/env python3
"""Measure a flamingo policy: how high does the lifted foot get, and how often
are BOTH feet still on the ground?

The user saw the published flamingo keep both feet on the floor, and the other
session measured that policy from the site's replay file: swing foot site at
0.0348 m, both feet down in 96.5% of the frames. This measures the same two
quantities, in the simulation, for any exported flamingo ONNX — so the
XL330 baseline and the new HD-1910 policy can be put side by side.

    python measure_flamingo.py --task Mjlab-FlamingoCycleHard-Flat-MicroDuck \\
        --onnx <policy.onnx> [--seconds 10]

How it measures:

* **Planted is read from the contact sensor, not from the site height.** The
  task defines a `feet_ground_contact` sensor (the two foot collision geoms,
  left first, right second), and its `found` field is the ground truth for
  "is this foot touching the floor". The earlier version of this script
  guessed it from the foot site's height, which the duck's own bouncing
  invalidates: the whole body rises and falls, so a foot that never lifts can
  still be far above its own minimum. The height is still measured — it is the
  answer to "how high does the foot get" — but it no longer decides what
  counts as planted.
* The foot site positions come from the task's own MJCF: the env gives the
  joint angles and the root pose; `mj_forward` on a fresh copy of that model
  gives the site positions, which is the same number the replay file carries.
* The swing foot is the one that is NOT in contact while the other one is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

FOOT_SITES = ("left_foot", "right_foot")
SENSOR = "feet_ground_contact"


def build(task: str, device: str, seed: int = 0):
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = 1
    cfg.seed = seed
    episode_s = float(cfg.episode_length_s)
    # The terminations STAY ON, but the reset is done by hand.
    #
    # With mjlab's auto_reset the environment is reset INSIDE step(), before it
    # returns (manager_based_rl_env.py:440), so the frame where the duck fell
    # over is never observed — the reading comes back already reset. That
    # makes "upright_pct" meaningless (it reads 100% while the max tilt sits
    # just under the 70 degree gate).
    #
    # With auto_reset off, `step` reports the termination and leaves the
    # fallen duck in place, so the last frame of each episode IS the fall.
    # The script then resets the environment itself, which also gives the
    # episode boundary the measurement needs.
    cfg.auto_reset = False
    cfg.episode_length_s = 1e5
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env.common_step_counter = 10 ** 9
    return env, episode_s, cfg


def load_policy(onnx: str):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return lambda obs: sess.run(None, {name: obs})[0]


def foot_found(env, num_steps: int) -> list[tuple[bool, bool]]:
    """Per-step (left in contact, right in contact) from the contact sensor."""
    out: list[tuple[bool, bool]] = []
    sensor = env.scene.sensors.get(SENSOR) if hasattr(env.scene, "sensors") else None
    if sensor is None:
        return out
    for _ in range(num_steps):
        found = sensor.data.found
        found = found.reshape(found.shape[0], -1)[:, :2]
        row = found[0].detach().cpu().numpy()
        out.append((bool(row[0] > 0.5), bool(row[1] > 0.5)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--label", default=None)
    args = ap.parse_args(argv)

    env, episode_s, cfg = build(args.task, args.device)
    policy = load_policy(args.onnx)

    # A fresh copy of the task's own model, for the site positions.
    model = cfg.scene.entities["robot"].spec_fn().compile()
    data = mujoco.MjData(model)
    site_ids = {}
    for i in range(model.nsite):
        name = model.site(i).name
        if name in FOOT_SITES:
            site_ids[name] = i
    if set(site_ids) != set(FOOT_SITES):
        print(f"error: the model has no {FOOT_SITES} sites (found {sorted(site_ids)})")
        env.close()
        return 2
    hinge_ids = [i for i in range(model.njnt)
                 if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]

    seconds = args.seconds or episode_s
    steps = int(seconds / env.step_dt)
    step_dt = env.step_dt
    env.reset()
    obs = env.observation_manager.compute(update_history=True)
    actor = obs["actor"]

    sensor = env.scene.sensors.get(SENSOR) if hasattr(env.scene, "sensors") else None
    if sensor is None:
        print(f"error: this task has no {SENSOR} sensor — the measurement needs it")
        env.close()
        return 3

    heights: dict[str, list[float]] = {name: [] for name in FOOT_SITES}
    contacts: list[tuple[bool, bool]] = []
    commands: list[tuple[float, float]] = []
    tilts: list[float] = []
    sensor_shape = None
    fell = 0
    steps_in_episode = 0
    episode_lengths: list[int] = []
    for _ in range(steps):
        action = policy(actor.detach().cpu().numpy().astype(np.float32))
        action = torch.as_tensor(np.asarray(action), dtype=torch.float32, device=args.device)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        obs, _, terminated, _, _ = env.step(action)
        actor = obs["actor"]

        found = sensor.data.found
        if sensor_shape is None:
            sensor_shape = tuple(found.shape)
        found = found.reshape(found.shape[0], -1)[:, :2]
        row = found[0].detach().cpu().numpy()
        contacts.append((bool(row[0] > 0.5), bool(row[1] > 0.5)))

        # Trunk tilt from the world gravity vector in the root's frame. A duck
        # that has fallen over also has "both feet on the ground", so without
        # this the measurement would credit a collapse as a clean two-foot
        # stand. The task's own termination is 70 degrees.
        quat = env.scene["robot"].data.root_link_quat_w[0].cpu().numpy()
        w, x, y, z = quat
        up_z = 1.0 - 2.0 * (x * x + y * y)
        tilts.append(float(np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0)))))

        # The task's own command: twist = [flag, side, 0]. flag = 1 means
        # "stand on one foot", side = +1 means the RIGHT foot is the one that
        # stays down (-1 = left). The side is drawn at random, so the stance
        # foot can only be judged against the command in force at that moment.
        cmd = env.command_manager.get_command("twist")[0]
        commands.append((float(cmd[0]), float(cmd[1])))

        robot = env.scene["robot"]
        qpos = data.qpos
        qpos[0:3] = robot.data.root_link_pos_w[0].cpu().numpy()
        qpos[3:7] = robot.data.root_link_quat_w[0].cpu().numpy()
        joints = robot.data.joint_pos[0].cpu().numpy()
        for slot, jid in enumerate(hinge_ids):
            if slot < len(joints):
                qpos[7 + slot] = joints[slot]
        mujoco.mj_forward(model, data)
        for name, sid in site_ids.items():
            heights[name].append(float(data.site_xpos[sid, 2]))

        # The reset is ours (auto_reset is off), so this frame is the LAST one
        # of the episode: the duck is on its way down. Record how long the
        # episode lasted, then start a fresh one.
        if bool(terminated[0]):
            fell += 1
            episode_lengths.append(steps_in_episode)
            steps_in_episode = 0
            env.reset()

    env.close()

    result = {"label": args.label or Path(args.onnx).stem, "task": args.task,
              "onnx": args.onnx, "steps": steps, "seconds": round(seconds, 2),
              "planted_source": f"{SENSOR} contact sensor (found)",
              "sensor_found_shape": sensor_shape,
              "episodes_fell_over": fell,
              "fall_rate_per_1000_steps": round(1000.0 * fell / len(contacts), 1),
              "auto_reset": False}

    # How long the duck stayed up before it fell. This is the number that says
    # "can it hold the pose", and it does not depend on how the tilt is
    # sampled — a fall is a fall.
    if episode_lengths:
        result["episode_length_steps"] = {
            "mean": round(sum(episode_lengths) / len(episode_lengths), 1),
            "min": min(episode_lengths),
            "max": max(episode_lengths),
        }
        result["mean_seconds_upright_before_fall"] = round(
            sum(episode_lengths) / len(episode_lengths) * step_dt, 2)

    # Trunk tilt, measured with the reset done by hand: the frame where the
    # duck went down IS observed, so the tilt distribution includes the falls.
    upright = [t for t in tilts if t < 70.0]
    result["trunk_tilt_deg"] = {
        "mean": round(sum(tilts) / len(tilts), 1),
        "max": round(max(tilts), 1),
        "upright_pct": round(100.0 * len(upright) / len(tilts), 1),
    }

    # Only the frames where the duck is actually upright say anything about
    # the posture — a collapsed duck has both feet on the floor for free.
    upright_idx = [i for i, t in enumerate(tilts) if t < 70.0]
    if upright_idx:
        cu = [contacts[i] for i in upright_idx]
        left = [c[0] for c in cu]
        right = [c[1] for c in cu]
        both = [a and b for a, b in zip(left, right)]
        single = [a != b for a, b in zip(left, right)]
        result["upright_only"] = {
            "both_feet_planted_pct": round(100.0 * sum(both) / len(both), 1),
            "single_support_pct": round(100.0 * sum(single) / len(single), 1),
        }

    left = [c[0] for c in contacts]
    right = [c[1] for c in contacts]
    both = [a and b for a, b in zip(left, right)]
    single = [a != b for a, b in zip(left, right)]
    neither = [not a and not b for a, b in zip(left, right)]

    result["both_feet_planted_pct"] = round(100.0 * sum(both) / len(both), 1)
    result["single_support_pct"] = round(100.0 * sum(single) / len(single), 1)
    result["neither_pct"] = round(100.0 * sum(neither) / len(neither), 1)
    result["planted_pct"] = {"left_foot": round(100.0 * sum(left) / len(left), 1),
                             "right_foot": round(100.0 * sum(right) / len(right), 1)}

    # The commanded posture, from the task's own command: the flamingo stands on
    # one foot (the side the command names) and lifts the other. Counting the
    # frames where THAT happens is the number that says whether the policy
    # learned the trick, as opposed to "some foot was off the floor somehow".
    #
    #   flag = 1  -> stand on one foot, the named side stays down
    #   flag = 0  -> stand on two feet
    #
    # The command's `side` is only meaningful while flag = 1 (it is zeroed
    # half the time while standing, to match the runtime's idle command).
    one_foot_frames = [i for i, (flag, _) in enumerate(commands) if flag > 0.5]
    one_foot_frames = [i for i in one_foot_frames if tilts[i] < 70.0]
    if one_foot_frames:
        correct = wrong = both_down = 0
        # A frame where NEITHER foot touches the floor is a hop, not a stand:
        # the duck is in the air, and nobody watching it would call that
        # "standing on one foot". It is neither correct nor wrong-footed, so it
        # gets its own number instead of being folded into the wrong-foot one.
        neither_down = 0
        for i in one_foot_frames:
            flag, side = commands[i]
            left, right = contacts[i]
            # side +1 -> the RIGHT foot is the stance foot.
            stance_down = right if side > 0 else left
            swing_down = left if side > 0 else right
            if stance_down and not swing_down:
                correct += 1
            elif swing_down and not stance_down:
                wrong += 1
            elif stance_down and swing_down:
                both_down += 1
            else:
                neither_down += 1
        n = len(one_foot_frames)
        result["one_foot_command_frames"] = n
        result["one_foot_command_pct_of_run"] = round(100.0 * n / len(contacts), 1)
        result["correct_single_support_pct"] = round(100.0 * correct / n, 1)
        result["wrong_foot_down_pct"] = round(100.0 * wrong / n, 1)
        result["both_down_while_asked_pct"] = round(100.0 * both_down / n, 1)
        result["one_foot_frames_neither_foot_down_pct"] = round(100.0 * neither_down / n, 1)

        # Per side. The command names which foot stays down, so a policy that
        # only ever balances on one leg would score well on the combined
        # number while failing half the requests. Splitting by side is what
        # tells "stands on one foot" apart from "stands on THAT foot".
        #
        # A frame whose side is ZERO is not counted against either side: the
        # command zeroes the side half the time (the runtime's idle command),
        # so the policy was never told which foot to lift. Counting those
        # frames made v1's left stance read 5 mm while the scripted command
        # showed the same checkpoint holding that side with the swing foot
        # 173 mm in the air -- the average was diluted by frames that were
        # never about that side. They are counted on their own instead.
        side_zero_frames = [i for i in one_foot_frames if abs(commands[i][1]) < 0.5]
        per_side: dict[str, dict] = {}
        for side_name, is_right in (("right_stance", True), ("left_stance", False)):
            frames = [i for i in one_foot_frames
                      if (commands[i][1] > 0) == is_right and abs(commands[i][1]) >= 0.5]
            if not frames:
                continue
            ok = 0
            for i in frames:
                left, right = contacts[i]
                stance_down = right if is_right else left
                swing_down = left if is_right else right
                if stance_down and not swing_down:
                    ok += 1
            per_side[side_name] = {
                "frames": len(frames),
                "correct_single_support_pct": round(100.0 * ok / len(frames), 1),
            }
        result["per_side"] = per_side
        result["side_zero_frames"] = len(side_zero_frames)
        result["side_zero_pct_of_one_foot_frames"] = (
            round(100.0 * len(side_zero_frames) / len(one_foot_frames), 1)
            if one_foot_frames else 0.0)
        sides = list(per_side.values())
        if len(sides) == 2:
            best = max(s["correct_single_support_pct"] for s in sides)
            worst = min(s["correct_single_support_pct"] for s in sides)
            result["side_gap_pct"] = round(best - worst, 1)

    # Which foot actually left the ground, over the whole run.
    left_lifted = [i for i in range(len(contacts)) if not contacts[i][0]]
    right_lifted = [i for i in range(len(contacts)) if not contacts[i][1]]
    result["left_lifted_pct"] = round(100.0 * len(left_lifted) / len(contacts), 1)
    result["right_lifted_pct"] = round(100.0 * len(right_lifted) / len(contacts), 1)

    # How high does the lifted foot get, during the steps where it IS lifted?
    # The reference is the OTHER foot's height in the same step: the duck's own
    # bounce moves both feet together, so the difference is the real clearance.
    swing: dict[str, dict] = {}
    for slot, name in enumerate(FOOT_SITES):
        other = "right_foot" if name == "left_foot" else "left_foot"
        other_slot = 1 - slot
        lifted = [i for i in range(len(contacts))
                  if not contacts[i][slot] and contacts[i][other_slot]]
        if not lifted:
            continue
        clearances = [heights[name][i] - heights[other][i] for i in lifted]
        raw = [heights[name][i] for i in lifted]
        swing[name] = {
            "lifted_steps": len(lifted),
            "max_site_z_m": round(max(raw), 4),
            "max_clearance_over_other_foot_mm": round(1000.0 * max(clearances), 1),
            "mean_clearance_over_other_foot_mm": round(1000.0 * (sum(clearances) / len(clearances)), 1),
        }
    result["swing_foot"] = swing

    # The metric that actually matters, and the one the old policy fails.
    #
    # "Correct single support" only asks whether the RIGHT foot is down. A
    # policy can pass it while leaning the trunk 25 degrees and keeping BOTH
    # feet on the floor — that is what the published XL330 flamingo does. So
    # for every frame where the command asked for a one-foot stand, measure
    # how high the SWING foot actually got:
    #
    #   not_lifted   the swing foot is still on the ground (the fake stand)
    #   clearance    how far above the stance foot it is
    #
    # A policy that really stands on one foot has a small not_lifted share and
    # a clearance well above zero.
    swing_detail: dict[str, dict] = {}
    for side_name, is_right in (("right_stance", True), ("left_stance", False)):
        # The side must be NAMED: a frame whose side is zero is not about this
        # side (see the per-side block above).
        frames = [i for i in one_foot_frames
                  if (commands[i][1] > 0) == is_right and abs(commands[i][1]) >= 0.5]
        if not frames:
            continue
        swing_slot = 0 if is_right else 1   # the stance is right -> the swing is left
        stance_slot = 1 - swing_slot
        not_lifted = 0
        clearances = []
        for i in frames:
            if contacts[i][swing_slot]:
                not_lifted += 1
            clearances.append(heights[FOOT_SITES[swing_slot]][i]
                              - heights[FOOT_SITES[stance_slot]][i])
        n = len(frames)
        swing_detail[side_name] = {
            "frames": n,
            "swing_foot_never_left_ground_pct": round(100.0 * not_lifted / n, 1),
            "mean_swing_clearance_mm": round(1000.0 * sum(clearances) / n, 1),
            "max_swing_clearance_mm": round(1000.0 * max(clearances), 1),
        }
    result["swing_foot_detail"] = swing_detail

    # The same, over every one-foot frame regardless of side.
    if one_foot_frames:
        not_lifted_all = 0
        for i in one_foot_frames:
            is_right = commands[i][1] > 0
            swing_slot = 0 if is_right else 1
            if contacts[i][swing_slot]:
                not_lifted_all += 1
        result["one_foot_frames_swing_never_left_ground_pct"] = round(
            100.0 * not_lifted_all / len(one_foot_frames), 1)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
