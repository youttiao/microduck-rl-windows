"""诊断: 重定向时脚部 IK 目标有没有跟着漂 —— 用来判断根漂移是目标问题还是 IK 退化。

做法: 用管线的 HumanToRobotScaler 直接算左右脚 effector 的世界轨迹,
      再和机器人实际解出来的根轨迹对比。

用法:
    uv run python -I D:/duck/setup/probe_root_drift.py <robot> <bvh名>
"""
import sys
import pathlib

import numpy as np
import warp as wp

import soma_retargeter.io.bvh as bvh_utils
import soma_retargeter.pipelines.utils as pipeline_utils
from soma_retargeter.robotics.robot_registry import register_robots_path, registry
from soma_retargeter.utils.space_conversion_utils import FacingDirectionType, SpaceConverter

REPO = pathlib.Path(r"D:\duck\repos\soma-retargeter")
MOTIONS = REPO / "assets/motions/bvh"

wp.init()
register_robots_path(str(REPO / "assets/robotics"))


def main() -> int:
    robot = sys.argv[1] if len(sys.argv) > 1 else "microduck"
    motion = sys.argv[2] if len(sys.argv) > 1 else "Neutral_walk_forward_002__A057"

    entry = registry.get(robot)
    ret_cfg = pipeline_utils.get_retargeter_config("soma", robot)
    scaler_path = pathlib.Path(entry.manifest_dir) / ret_cfg["human_robot_scaler_config"]

    skeleton, animation = bvh_utils.load_bvh(str(MOTIONS / f"{motion}.bvh"))
    from soma_retargeter.robotics.human_to_robot_scaler import HumanToRobotScaler
    scaler = HumanToRobotScaler(skeleton, str(scaler_path))

    conv = SpaceConverter(FacingDirectionType.MUJOCO)
    bvh_tx = conv.transform(wp.transform_identity())
    eff = scaler.compute_effectors_from_buffer(animation, True, bvh_tx)  # (F, M, 7)
    names = scaler.effector_names()
    print(f"robot={robot}  motion={motion}  scale={scaler.human_scale_ratio:.5f}")
    print(f"effector 数量: {len(names)} -> {names}")
    print()

    # 把公式拆开: effector.p = pose.p * scale + R(q) * offset.p
    import soma_retargeter.utils.pose_utils as pose_utils
    gp = np.asarray(pose_utils.compute_global_poses_batch(
        skeleton, animation.local_transforms, bvh_tx))
    print("=== 人体全局姿态 (未缩放) 的 Y 分量 ===")
    for jname in ["Hips", "LeftFoot", "RightFoot"]:
        if jname not in skeleton.joint_names:
            continue
        k = skeleton.joint_names.index(jname)
        col = gp[:, k, 1]
        print(f"  {jname:10s} Y: min={col.min():+.4f} max={col.max():+.4f} "
              f"跨度={col.max()-col.min():.4f}   (缩放后 {col.max()-col.min():.4f}*{scaler.human_scale_ratio:.4f}"
              f"={ (col.max()-col.min())*scaler.human_scale_ratio:.4f})")
    print()

    for jname in ["Hips", "LeftFoot", "RightFoot"]:
        if jname not in names:
            continue
        k = names.index(jname)
        p = eff[:, k, 0:3]
        print(f"  {jname:10s} 目标世界轨迹: 首={np.round(p[0],4)} 末={np.round(p[-1],4)}")
        for ax, n in enumerate("XYZ"):
            col = p[:, ax]
            print(f"      {n}: min={col.min():+.4f} max={col.max():+.4f} 跨度={col.max()-col.min():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
