"""校验 Web 面板的几何管线是否和 Newton 一致。

之前手写的 MJCF 正向运动学是错的: Newton 的关节语义和 MuJoCo 不同
(关节绕**父 body 坐标系**里的轴转, 而且关节旋转会**带走该 body 自身的位置**)。
参考姿态(全零)下两者一致, 一有非零关节角就散架 —— 所以只能靠 Newton 自己算。

本脚本做两件事:
  1) 用 Newton 的批量 FK 在**非零关节角**下算一次, 打印各 body 的位移
  2) 报告机器人在参考姿态下的世界包围盒 (前端用它自动取景)

用法:
    uv run python -I D:/duck/setup/check_render_geometry.py [robot]
"""
import pathlib
import sys

import numpy as np
import warp as wp

REPO = pathlib.Path(r"D:\duck\repos\soma-retargeter")
sys.path.insert(0, r"D:\duck\setup\soma_web")
sys.path.insert(0, r"D:\duck\setup")

import newton  # noqa: E402
import server  # noqa: E402
import soma_retargeter.pipelines.utils as pu  # noqa: E402
from soma_retargeter.robotics.robot_registry import register_robots_path  # noqa: E402

wp.init()
register_robots_path(str(REPO / "assets/robotics"))


def main() -> int:
    robot = sys.argv[1] if len(sys.argv) > 1 else "microduck"

    mjcf, _ = server.parse_robot_desc(robot)
    rb = pu.create_robot_builder(robot)
    b = newton.ModelBuilder()
    b.add_world(rb, wp.transform_identity())
    model = b.finalize()
    state = model.state()

    act = [l.split("/")[-1] for l in model.joint_label if "freejoint" not in l]
    bl = [l.split("/")[-1] for l in model.body_label]
    dof = {n: i for i, n in enumerate(act)}

    # 1) 非零关节角下的 Newton FK
    jq = np.zeros((1, model.joint_coord_count), dtype=np.float32)
    jt = model.joint_type.numpy()
    qstart = model.joint_q_start.numpy()
    fi = int(np.where(jt == int(newton.JointType.FREE))[0][0])
    jq[0, qstart[fi]:qstart[fi] + 7] = [0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 1.0]
    vals = {"left_knee": 0.6, "left_hip_pitch": -0.4, "right_ankle": 0.3, "head_yaw": 0.25}
    ji = {l.split("/")[-1]: i for i, l in enumerate(model.joint_label)}
    for jn, v in vals.items():
        jq[0, qstart[ji[jn]]] = v

    from newton._src.sim.ik.ik_common import eval_fk_batched
    bq_wp = wp.empty((1, model.body_count), dtype=wp.transform)
    bqd_wp = wp.empty((1, model.body_count), dtype=wp.spatial_vector)
    eval_fk_batched(model, wp.array2d(jq, dtype=wp.float32),
                    wp.zeros((1, model.joint_dof_count), dtype=wp.float32),
                    bq_wp, bqd_wp)
    bq = bq_wp.numpy()[0]

    print(f"=== {robot}: Newton 批量 FK, 非零关节角 {vals} ===")
    for nm in bl:
        print(f"  {nm:18s} pos={np.round(bq[bl.index(nm)][:3], 4)}")

    # 2) 参考姿态的包围盒
    bb = server._reference_bbox(robot)
    print()
    print(f"  参考姿态包围盒: size={np.round(bb['size'], 4)}  center={np.round(bb['center'], 4)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
