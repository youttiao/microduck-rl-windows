"""检查 MicroDuck 的 MJCF 能否被 NVIDIA Newton 加载,以及它的关节/自由度结构。

用法:
    uv run python D:/duck/setup/probe_microduck_mjcf.py <path/to/microduck.xml>
"""
import sys

import newton
import warp as wp


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else (
        "assets/robotics/pollen/microduck/desc/microduck.xml"
    )

    wp.init()
    builder = newton.ModelBuilder()
    builder.add_mjcf(path)
    print("[OK] add_mjcf 成功")
    print(builder)

    print("\n=== 关节 (joint labels) ===")
    for i, name in enumerate(builder.joint_label):
        axis = builder.joint_axis[i]
        jtype = builder.joint_type[i]
        lo = builder.joint_limit_lower[i]
        hi = builder.joint_limit_upper[i]
        print(
            f"  {i:2d}  {name:22s}  type={jtype}  axis=({axis[0]:.0f},{axis[1]:.0f},{axis[2]:.0f})"
            f"  range=[{lo:.3f}, {hi:.3f}]"
        )

    print(f"\n关节总数: {builder.joint_count}")
    print(f"坐标数 (DOF): {builder.joint_coord_count}")
    print(f"body 总数: {builder.body_count}")
    print("body 列表:")
    for i, name in enumerate(builder.body_label):
        print(f"  {i:2d}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
