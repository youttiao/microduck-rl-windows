"""无头版 "Robot Configurator" —— 为任意机器人生成 SOMA Retargeter 配置。

上游 NVIDIA/soma-retargeter 只提供了交互式 3D 配置器 (app/tools/robot_config_generator.py)。
本模块复用它的核心计算逻辑 (对齐、缩放、偏移), 但不需要 3D 视口, 可以在命令行/服务里跑。

命令行用法:
    uv run python D:/duck/setup/gen_soma_robot_config.py \
        --robot microduck \
        --out D:/duck/repos/soma-retargeter/assets/robotics/pollen/microduck \
        --mapping D:/duck/setup/microduck_mapping.json \
        [--xform pipeline|configurator] [--scale auto|pelvis|<float>] [--write]

也可以当模块用 (web 面板就是这样):
    from gen_soma_robot_config import build_scaler_config
    cfg = build_scaler_config("microduck", mapping, "configurator", "pelvis")

产出的文件 (与 GUI 的 "Save Configs" 完全一致):
    <out>/manifest.json
    <out>/configs/soma_to_<robot>_retargeter_config.json
    <out>/configs/soma_to_<robot>_scaler_config.json
    <out>/configs/<robot>_post_processing_config.json
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import warp as wp

import newton

import soma_retargeter.io.bvh as bvh_utils
import soma_retargeter.pipelines.utils as pipeline_utils
import soma_retargeter.utils.newton_utils as newton_utils
from soma_retargeter.animation.skeleton import SkeletonInstance
from soma_retargeter.io.utils import load_json, save_json
from soma_retargeter.robotics.robot_registry import register_robots_path
from soma_retargeter.utils.space_conversion_utils import FacingDirectionType, SpaceConverter

REPO = pathlib.Path("D:/duck/repos/soma-retargeter")
GENERATOR_CONFIG = REPO / "app/tools/assets/robot_configurator/robot_config_generator_config.json"

# SOMA 参考骨架颜色 (与上游配置器一致, 这里只占位)
SOMA_COLOR = wp.vec3(0.4, 0.6, 0.9)

# 上游 post-processing 里的 effector 权重 (复刻 _build_post_processing_config)
_EFFECTOR_JOINTS = [
    ("Hips",      [30.0,  8.0]),
    ("LeftLeg",   [1.5,   0.15]),
    ("LeftShin",  [1.0,   1.0]),
    ("LeftFoot",  [10.0,  2.0]),
    ("RightLeg",  [1.5,   0.15]),
    ("RightShin", [1.0,   1.0]),
    ("RightFoot", [10.0,  2.0]),
]


def _compute_local_offset(source_tx: wp.transform, target_tx: wp.transform) -> wp.transform:
    """与上游 app/tools/robot_config_generator.py 中同名函数完全一致。"""
    offset_q = wp.normalize(wp.mul(wp.quat_inverse(source_tx.q), target_tx.q))
    offset_p = wp.quat_rotate(wp.quat_inverse(target_tx.q), target_tx.p - source_tx.p)
    return wp.transform(offset_p, offset_q)


def compute_robot_bbox_height(model, state) -> float:
    """机器人所有碰撞形状在世界坐标下的 Z 跨度 (复刻上游 _compute_robot_bbox_height)。"""
    aabb_lower = model.shape_collision_aabb_lower.numpy()
    aabb_upper = model.shape_collision_aabb_upper.numpy()
    shape_bodies = model.shape_body.numpy()
    shape_tfs = model.shape_transform.numpy()
    body_q = state.body_q.numpy()

    min_z, max_z = float("inf"), float("-inf")
    for i in range(model.shape_count):
        body_idx = int(shape_bodies[i])
        if body_idx < 0:
            continue
        lo, hi = aabb_lower[i], aabb_upper[i]
        shape_tx = wp.transform(*shape_tfs[i])
        body_tx = wp.transform(*body_q[body_idx])
        world_tx = wp.transform_multiply(body_tx, shape_tx)
        for cx in (lo[0], hi[0]):
            for cy in (lo[1], hi[1]):
                for cz in (lo[2], hi[2]):
                    z = float(wp.transform_point(world_tx, wp.vec3(cx, cy, cz))[2])
                    min_z = min(min_z, z)
                    max_z = max(max_z, z)
    return (max_z - min_z) if max_z > min_z else float("nan")


def build_robot_model(robot_name: str):
    """按上游 _load_robot 的方式构建 Newton 模型并跑一次 FK。"""
    robot_builder = pipeline_utils.create_robot_builder(robot_name)
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.add_world(robot_builder, wp.transform_identity())
    model = builder.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return model, state


def load_soma(xform_mode: str):
    """加载 SOMA 零姿态骨架 (复刻上游 _load_soma)。"""
    converter = SpaceConverter(FacingDirectionType.MUJOCO)
    bvh_path = pipeline_utils.get_source_zero_pose_asset_path(pipeline_utils.SourceType.SOMA)
    skeleton, animation = bvh_utils.load_bvh(bvh_path)

    base_xform = converter.transform(wp.transform_identity())
    if xform_mode == "configurator":
        # 上游配置器额外乘了一个 90° Z 的视口旋转 —— 必须用它, 否则偏移的四元数全错
        z_rot = wp.transform(
            wp.vec3(0, 0, 0),
            wp.quat_from_axis_angle(wp.vec3(0, 0, 1), wp.radians(90.0)),
        )
        xform = wp.mul(z_rot, base_xform)
    else:
        xform = base_xform

    instance = SkeletonInstance(skeleton, SOMA_COLOR, xform)
    instance.set_local_transforms(animation.get_local_transforms(0))
    return skeleton, instance


def build_scaler_config(robot_name: str, mapping: dict, xform_mode: str = "configurator",
                        scale_spec: str | float = "auto") -> tuple[dict, dict]:
    """算出某个机器人的 scaler 配置 (缩放比 + 参考姿态 + 逐关节偏移)。

    Args:
        robot_name: 已注册的机器人名
        mapping: SOMA 关节 -> 机器人 body 名
        xform_mode: "configurator" (正确) 或 "pipeline"
        scale_spec: "auto" (包围盒高) / "pelvis" (髋高) / 具体数值

    Returns:
        (scaler_config, info) —— info 里是缩放比、body 名字表等辅助信息
    """
    model, state = build_robot_model(robot_name)
    body_label_to_idx = {
        newton_utils.get_name_from_label(l): i for i, l in enumerate(model.body_label)
    }
    reference_joint_q = model.joint_q.numpy().copy()
    body_q = state.body_q.numpy()

    soma_skeleton, soma_instance = load_soma(xform_mode)

    soma_instance.scale = 1.0
    np_soma = soma_instance.compute_global_transforms()
    soma_height = float(np_soma[:, 2].max() - np_soma[:, 2].min())

    if scale_spec == "auto":
        robot_height = compute_robot_bbox_height(model, state)
        scale = robot_height / soma_height
    elif scale_spec == "pelvis":
        hips_link = mapping.get("Hips")
        body_idx = body_label_to_idx.get(hips_link, -1)
        soma_hips_idx = soma_skeleton.joint_index("Hips")
        if body_idx < 0 or soma_hips_idx < 0:
            raise ValueError("pelvis 缩放需要把 Hips 映射到机器人的某个连杆")
        scale = float(body_q[body_idx][2]) / float(np_soma[soma_hips_idx][2])
    else:
        scale = float(scale_spec)

    soma_instance.scale = scale
    np_soma_scaled = soma_instance.compute_global_transforms()

    joint_offsets = {}
    for joint, link in mapping.items():
        if not link:
            continue
        body_idx = body_label_to_idx.get(link, -1)
        if body_idx < 0:
            raise ValueError(f"机器人上没有名为 '{link}' 的 body")
        soma_idx = soma_skeleton.joint_index(joint)
        if soma_idx < 0:
            raise ValueError(f"SOMA 骨架里没有关节 {joint}")
        off = _compute_local_offset(
            wp.transform(*np_soma_scaled[soma_idx]),
            wp.transform(*body_q[body_idx]),
        )
        t, q = off.p, off.q
        joint_offsets[joint] = [
            [round(float(t[0]), 4), round(float(t[1]), 4), round(float(t[2]), 4)],
            [round(float(q[0]), 4), round(float(q[1]), 4),
             round(float(q[2]), 4), round(float(q[3]), 4)],
        ]

    scaler = {
        "human_type": "soma",
        "human_root": "Hips",
        "robot_type": robot_name,
        "robot_root": mapping.get("Hips") or "",
        "human_scale_ratio": float(scale),
        "reference_joint_q": [round(float(v), 10) for v in reference_joint_q],
        "human_joint_offsets": joint_offsets,
    }
    info = {
        "scale": float(scale),
        "soma_height": soma_height,
        "body_label_to_idx": body_label_to_idx,
        "reference_joint_q": reference_joint_q,
        "model": model,
        "state": state,
    }
    return scaler, info


def build_retargeter_config(robot_name: str, mapping: dict, weights: dict | None = None,
                             overrides: dict | None = None) -> dict:
    """按上游 _save_mapping 的格式生成 retargeter 配置。

    Args:
        mapping: SOMA 关节 -> body 名 (没列出来的关节就不映射)
        weights: {SOMA关节: [t_weight, r_weight]}, 不给就用生成器默认值
        overrides: 额外覆盖 ik_iterations / joint_limit_weight 等
    """
    cfg = load_json(GENERATOR_CONFIG)
    soma_joints = cfg["soma_joints"]
    default_weights = cfg["default_soma_weights"]

    ik_table = {}
    for joint in soma_joints:
        link = mapping.get(joint)
        if not link:
            continue
        if weights and joint in weights:
            w = weights[joint]
        else:
            w = default_weights[joint]
        ik_table[joint] = {
            "t_body": link,
            "r_body": link,
            "t_weight": round(float(w[0]), 4),
            "r_weight": round(float(w[1]), 4),
        }

    data = {
        **cfg["default_ik_params"],
        "smooth_joint_filter_weight": 0.0,
        "human_robot_scaler_config": f"configs/soma_to_{robot_name}_scaler_config.json",
        "post_processing": {"robot_config": f"configs/{robot_name}_post_processing_config.json"},
        "ik_match_table": ik_table,
    }
    if overrides:
        data.update(overrides)
    return data


def build_post_processing_config(mapping: dict) -> dict:
    """复刻上游 _build_post_processing_config。"""
    effectors, effector_order = {}, []
    for joint, weights in _EFFECTOR_JOINTS:
        link = mapping.get(joint)
        if link:
            effectors[link] = weights
            effector_order.append(joint)

    def _idx(joint):
        return effector_order.index(joint) if joint in effector_order else -1

    ik_limbs = {}
    left = [_idx("LeftLeg"), _idx("LeftShin"), _idx("LeftFoot")]
    if all(i >= 0 for i in left):
        ik_limbs["LeftFoot"] = {"effectors": left, "hint_reference": left[1],
                                "hint_offset": [0.25, 0.0, 0.0]}
    right = [_idx("RightLeg"), _idx("RightShin"), _idx("RightFoot")]
    if all(i >= 0 for i in right):
        ik_limbs["RightFoot"] = {"effectors": right, "hint_reference": right[1],
                                 "hint_offset": [0.25, 0.0, 0.0]}

    return {
        "contact_correction": {
            "transition_frames": 4,
            "propagation_ratio": 0.4,
            "rotation_propagation_ratio": 0.15,
            "enable_flatten_foot_plant": True,
            "sole_normal_local": [0.0, 0.0, 1.0],
        },
        "limb_stabilizer": {
            "ik_iterations": 20,
            "joint_limit_weight": 10.0,
            "effectors": effectors,
            "ik_root": 0,
            "root_correction_ratio": 1.0,
            "root_smooth_alpha": 0.8,
            "ik_limbs": ik_limbs,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True, help="机器人名 (必须已注册)")
    ap.add_argument("--out", required=True, help="机器人资源目录 (会写 manifest.json 与 configs/)")
    ap.add_argument("--mapping", required=True, help="SOMA 关节 -> 机器人 link 的映射 JSON")
    ap.add_argument("--xform", choices=["pipeline", "configurator"], default="configurator")
    ap.add_argument("--scale", default="auto", help="auto (包围盒) / pelvis (髋高) / 具体数值")
    ap.add_argument("--description", default=None, help="manifest 里的 desc 描述 (默认读已有的)")
    ap.add_argument("--write", action="store_true", help="真正落盘 (默认只打印预览)")
    args = ap.parse_args()

    register_robots_path(str(REPO / "assets/robotics"))
    out_dir = pathlib.Path(args.out)
    mapping = load_json(args.mapping)

    scaler_data, info = build_scaler_config(args.robot, mapping, args.xform, args.scale)
    retargeter_data = build_retargeter_config(args.robot, mapping)
    post_processing_data = build_post_processing_config(mapping)

    print(f"[INFO] human_scale_ratio = {info['scale']:.6f}")
    for joint, off in scaler_data["human_joint_offsets"].items():
        print(f"  {joint:12s} t={off[0]} q={off[1]}")

    manifest_path = out_dir / "manifest.json"
    desc = args.description
    if desc is None:
        if manifest_path.exists():
            desc = load_json(manifest_path)["targets"][0]["desc"]
        else:
            raise ValueError("需要 --description, 或已存在的 manifest.json")

    manifest = {
        "targets": [{
            "name": args.robot,
            "desc": desc,
            "retarget_configs": {"soma": f"configs/soma_to_{args.robot}_retargeter_config.json"},
        }]
    }

    print()
    print("=== 将要写入的文件 ===")
    for name, data in [
        ("manifest.json", manifest),
        (f"configs/soma_to_{args.robot}_scaler_config.json", scaler_data),
        (f"configs/soma_to_{args.robot}_retargeter_config.json", retargeter_data),
        (f"configs/{args.robot}_post_processing_config.json", post_processing_data),
    ]:
        print(f"  {name}  ({len(json.dumps(data))} bytes)")

    if not args.write:
        print("\n(预览模式, 加 --write 才会落盘)")
        return 0

    (out_dir / "configs").mkdir(parents=True, exist_ok=True)
    save_json(manifest_path, manifest)
    save_json(out_dir / f"configs/soma_to_{args.robot}_scaler_config.json", scaler_data)
    save_json(out_dir / f"configs/soma_to_{args.robot}_retargeter_config.json", retargeter_data)
    save_json(out_dir / f"configs/{args.robot}_post_processing_config.json", post_processing_data)
    print(f"\n[OK] 已写入 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
