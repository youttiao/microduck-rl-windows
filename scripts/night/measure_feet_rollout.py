"""Measure the flamingo's feet in a fresh rollout: is one foot in the air, and how high?

The complaint the reward fix answers is "it starts with BOTH feet on the ground".
So the measurement has to answer exactly that, on the policy itself:

  * which foot is on the floor at each control step (MuJoCo's own contacts --
    the same thing the training's `feet_ground_contact` sensor reads);
  * how high the swing foot is (the `left_foot` / `right_foot` SITE height --
    the same quantity the `swing_foot_clear` reward is a Gaussian around).

The plant is the one the policy was trained against: `--servos xl330` for the
shipped policy, `hd1910` for the Feetech one. A preview measured with the
wrong plant would be measuring the wrong robot.

    python measure_feet.py --onnx <policy.onnx> --servos hd1910
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, r"D:\duck\repos\microduck-sim")

import mujoco
import numpy as np

from md_sim.policy import PolicySpec
from md_sim.render import DECIMATION, RenderOptions, _build_model, _build_policy, upstream

LEFT_GEOM = "left_foot_collision"
RIGHT_GEOM = "right_foot_collision"


def _floor_contacts(model, data) -> tuple[list[bool], list[bool]]:
    """Which feet are touching something that is not the duck."""
    left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, LEFT_GEOM)
    right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, RIGHT_GEOM)
    left = False
    right = False
    for i in range(data.ncon):
        con = data.contact[i]
        g1, g2 = con.geom1, con.geom2
        if g1 == left_id or g2 == left_id:
            other = g2 if g1 == left_id else g1
            if other != left_id and other != right_id:
                left = True
        if g1 == right_id or g2 == right_id:
            other = g2 if g1 == right_id else g1
            if other != left_id and other != right_id:
                right = True
    return left, right


def measure(onnx: Path, servos: str, twist, seconds: float, settle: float = 0.5) -> dict:
    ip = upstream.infer_policy()
    spec = PolicySpec(
        policy_id="measure",
        onnx=onnx,
        servos=servos,
        install_class="a",
    )
    model, data, bam_ctrl = _build_model(spec)
    options = RenderOptions(twist=tuple(twist))
    policy, _command = _build_policy(spec, options, ip, model, data, bam_ctrl)

    left_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    right_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

    dt = DECIMATION * model.opt.timestep
    steps = int(round(seconds / dt))

    left_z: list[float] = []
    right_z: list[float] = []
    left_down: list[bool] = []
    right_down: list[bool] = []

    for _ in range(steps):
        action = policy.infer()
        policy.apply_action(action)
        for _ in range(DECIMATION):
            if bam_ctrl is not None:
                bam_ctrl.update()
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        left_z.append(float(data.site_xpos[left_site][2]))
        right_z.append(float(data.site_xpos[right_site][2]))
        l, r = _floor_contacts(model, data)
        left_down.append(l)
        right_down.append(r)

    # The settle: the duck keeps holding its last target with the motors on.
    for _ in range(int(round(settle / dt))):
        for _ in range(DECIMATION):
            if bam_ctrl is not None:
                bam_ctrl.update()
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    return {
        "left_z": np.array(left_z),
        "right_z": np.array(right_z),
        "left_down": np.array(left_down),
        "right_down": np.array(right_down),
        "dt": dt,
    }


def report(name: str, m: dict) -> None:
    lz, rz = m["left_z"], m["right_z"]
    ld, rd = m["left_down"], m["right_down"]
    n = len(lz)
    both = int((ld & rd).sum())
    left_only_down = int((ld & ~rd).sum())
    right_only_down = int((~ld & rd).sum())
    neither = int((~ld & ~rd).sum())
    print(f"\n=== {name} ===")
    print(f"steps={n}  dt={m['dt']:.3f}s")
    print(f"左脚 site z: min={lz.min():.4f} max={lz.max():.4f} 均值={lz.mean():.4f}")
    print(f"右脚 site z: min={rz.min():.4f} max={rz.max():.4f} 均值={rz.mean():.4f}")
    print(f"两只都在地上: {both}/{n} ({both / n:.1%})")
    print(f"只有左脚着地: {left_only_down}/{n} ({left_only_down / n:.1%})")
    print(f"只有右脚着地: {right_only_down}/{n} ({right_only_down / n:.1%})")
    print(f"两只都离地: {neither}/{n} ({neither / n:.1%})")
    # The lift, in the second half (the policy has settled by then).
    tail = slice(n // 2, n)
    print(f"后半段 左脚 site z 的最大值: {lz[tail].max():.4f} m（摆动脚抬到这个高度）")
    print(f"后半段 两只都在地上的比例: {(ld & rd)[tail].sum()}/{len(lz[tail])}")
    # A timeline, so the shape of the motion is visible.
    step = max(1, n // 24)
    print("  t(s)   左脚z   右脚z   左着地 右着地")
    for i in range(0, n, step):
        print(f"  {i * m['dt']:5.2f}  {lz[i]:.4f}  {rz[i]:.4f}   "
              f"{'是' if ld[i] else '否':>4}  {'是' if rd[i] else '否':>4}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--servos", default="xl330")
    parser.add_argument("--twist", default="1,1,0", help="flag, side, yaw")
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()
    twist = tuple(float(v) for v in args.twist.split(","))
    m = measure(args.onnx, args.servos, twist, args.seconds)
    report(f"{args.onnx.name} [{args.servos}] twist={twist}", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
