"""SOMA Retargeter 本地 Web 面板 —— HTTP 服务 + 重定向 API。

给你一个在浏览器里并排看「人体动作 ↔ 鸭子重定向结果」的界面, 并且能实时改 IK 权重、
关节映射、缩放比然后重算。

启动 (用 soma-retargeter 自己的 venv):
    D:\\duck\\repos\\soma-retargeter\\.venv\\Scripts\\python.exe D:\\duck\\setup\\soma_web\\server.py

然后浏览器打开 http://127.0.0.1:8770/

API:
    GET  /                      -> 前端页面
    GET  /api/meta              -> 机器人 / 动作 / 当前配置
    GET  /api/robot/<name>      -> MJCF 结构 (body 树 / 关节 / mesh)
    GET  /api/mesh/<name>/<file>-> STL 文件
    GET  /api/motion/<name>     -> 人体骨架 + 逐帧世界姿态
    POST /api/retarget          -> 按给定参数重跑重定向, 返回鸭子逐帧世界姿态
"""

import json
import os
import pathlib
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import newton  # noqa: E402

REPO = pathlib.Path(r"D:\duck\repos\soma-retargeter")
WEB = pathlib.Path(__file__).resolve().parent / "web"
SETUP = pathlib.Path(r"D:\duck\setup")
MOTION_DIR = REPO / "assets/motions/bvh"
ROBOTIC_DIR = REPO / "assets/robotics"

sys.path.insert(0, str(SETUP))
sys.path.insert(0, str(REPO))

import warp as wp  # noqa: E402

import soma_retargeter.io.bvh as bvh_utils  # noqa: E402
import soma_retargeter.pipelines.utils as pipeline_utils  # noqa: E402
import soma_retargeter.utils.newton_utils as newton_utils  # noqa: E402
import soma_retargeter.utils.pose_utils as pose_utils  # noqa: E402
from soma_retargeter.io.utils import load_json  # noqa: E402
from soma_retargeter.robotics.robot_registry import (  # noqa: E402
    register_robots_path, list_available_targets, registry,
)
from soma_retargeter.utils.space_conversion_utils import (  # noqa: E402
    FacingDirectionType, SpaceConverter,
)

import gen_soma_robot_config as gencfg  # noqa: E402

wp.init()
register_robots_path(str(ROBOTIC_DIR))

BATCH_CONVERTER = SpaceConverter(FacingDirectionType.MUJOCO)
BVH_TX = BATCH_CONVERTER.transform(wp.transform_identity())

_lock = threading.Lock()


# ---------------------------------------------------------------- MJCF 解析

def _quat_to_mat(q):
    """(...,4) 四元数 [x,y,z,w] -> (...,3,3) 旋转矩阵。"""
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def _axis_angle_to_mat(axis, angle):
    """axis (3,), angle (F,) -> (F,3,3)。"""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    omc = 1.0 - c
    return np.stack([
        np.stack([c + x * x * omc, x * y * omc - z * s, x * z * omc + y * s], -1),
        np.stack([y * x * omc + z * s, c + y * y * omc, y * z * omc - x * s], -1),
        np.stack([z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc], -1),
    ], -2)


def parse_mjcf(mjcf_path: pathlib.Path) -> dict:
    """把 MJCF 抽成前端能用的结构: body 树 / 关节 / mesh。"""
    import xml.etree.ElementTree as ET

    root = ET.parse(mjcf_path).getroot()
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    bodies, joints, geoms = [], [], []

    def walk(elem, parent):
        for body in elem.findall("body"):
            name = body.get("name")
            pos = [float(v) for v in body.get("pos", "0 0 0").split()]
            quat = [float(v) for v in body.get("quat", "1 0 0 0").split()]
            bodies.append({"name": name, "parent": parent,
                           "pos": pos, "quat": [quat[1], quat[2], quat[3], quat[0]]})
            for j in body.findall("joint"):
                jn = j.get("name")
                if not jn:
                    continue
                rng = j.get("range")
                joints.append({
                    "name": jn,
                    "body": name,
                    "axis": [float(v) for v in j.get("axis", "0 0 1").split()],
                    "type": j.get("type", "hinge"),
                    "range": [float(v) for v in rng.split()] if rng else None,
                })
            for g in body.findall("geom"):
                mesh = g.get("mesh")
                if not mesh:
                    continue  # 碰撞几何体是基本图元, 不渲染
                gquat = [float(v) for v in g.get("quat", "1 0 0 0").split()]
                geoms.append({
                    "body": name,
                    "mesh": mesh,
                    "file": f"{meshdir}/{mesh}.stl" if meshdir else f"{mesh}.stl",
                    "pos": [float(v) for v in g.get("pos", "0 0 0").split()],
                    "quat": [gquat[1], gquat[2], gquat[3], gquat[0]],
                    "scale": [float(g.get("scale", "1"))] * 3,
                })
            walk(body, name)

    wb = root.find("worldbody")
    walk(wb if wb is not None else root, None)
    root_body = bodies[0]["name"] if bodies else None
    return {"bodies": bodies, "joints": joints, "geoms": geoms, "rootBody": root_body}


def _rpy_to_quat(rpy) -> list:
    """URDF 的 fixed-axis RPY (roll-pitch-yaw) -> 四元数 [x,y,z,w]。"""
    r, p, y = rpy
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return [
        float(cy * cp * sr - sy * sp * cr),
        float(cy * sp * cr + sy * cp * sr),
        float(sy * cp * cr - cy * sp * sr),
        float(cy * cp * cr + sy * sp * sr),
    ]


def parse_urdf(urdf_path: pathlib.Path) -> dict:
    """把 URDF 抽成和 parse_mjcf 同构的结构 (body 树 / 关节 / mesh)。"""
    import xml.etree.ElementTree as ET

    root = ET.parse(urdf_path).getroot()
    joints_xml = list(root.findall("joint"))

    child_of_parent = {}
    joint_by_child = {}
    for j in joints_xml:
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        child_of_parent[child] = parent
        joint_by_child[child] = j

    link_names = [l.get("name") for l in root.findall("link")]
    root_link = next((n for n in link_names if n not in child_of_parent),
                     link_names[0] if link_names else None)

    bodies, joints, geoms = [], [], []

    def walk(link_name, parent):
        link = next(l for l in root.findall("link") if l.get("name") == link_name)
        j = joint_by_child.get(link_name)
        pos, quat = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]
        if j is not None:
            o = j.find("origin")
            if o is not None:
                pos = [float(v) for v in o.get("xyz", "0 0 0").split()]
                quat = _rpy_to_quat([float(v) for v in o.get("rpy", "0 0 0").split()])
            jtype = j.get("type", "revolute")
            axis_el = j.find("axis")
            axis = [float(v) for v in axis_el.get("xyz", "0 0 1").split()] if axis_el is not None else [0.0, 0.0, 1.0]
            lim = j.find("limit")
            rng = [float(lim.get("lower", 0.0)), float(lim.get("upper", 0.0))] if lim is not None else None
            joints.append({"name": j.get("name"), "body": link_name, "axis": axis,
                           "type": jtype, "range": rng})
        bodies.append({"name": link_name, "parent": parent, "pos": pos, "quat": quat})

        for vis in link.findall("visual"):
            m = vis.find("geometry/mesh")
            if m is None:
                continue
            vo = vis.find("origin")
            vpos = [float(v) for v in vo.get("xyz", "0 0 0").split()] if vo is not None else [0.0, 0.0, 0.0]
            vquat = _rpy_to_quat([float(v) for v in vo.get("rpy", "0 0 0").split()]) if vo is not None else [0.0, 0.0, 0.0, 1.0]
            sc = [float(v) for v in m.get("scale", "1 1 1").split()]
            geoms.append({"body": link_name, "mesh": m.get("filename"),
                          "file": m.get("filename"),
                          "pos": vpos, "quat": vquat, "scale": sc})

        for child, parent_link in child_of_parent.items():
            if parent_link == link_name:
                walk(child, link_name)

    if root_link:
        walk(root_link, None)
    return {"bodies": bodies, "joints": joints, "geoms": geoms, "rootBody": root_link}


def _robot_desc_base(robot: str):
    """返回 (desc 目录, desc dict)。desc 里是 xml_path (MJCF) 或 urdf_path (URDF)。"""
    entry = registry.get(robot)
    desc = entry.desc
    base = pathlib.Path(entry.manifest_dir)
    if "newton_asset" in desc:
        base = pathlib.Path(newton.utils.download_asset(desc["newton_asset"]))
    return base, desc


def _robot_desc_file(robot: str) -> pathlib.Path:
    """返回机器人描述文件 (MJCF 的 .xml 或 URDF 的 .urdf) 的完整路径。"""
    base, desc = _robot_desc_base(robot)
    if "xml_path" in desc:
        return base / desc["xml_path"]
    if "urdf_path" in desc:
        return base / desc["urdf_path"]
    raise ValueError(f"不支持的机器人描述: {desc}")


def _robot_mesh_dir(robot: str) -> pathlib.Path:
    """mesh 文件的基准目录 = 描述文件所在目录 (MJCF 的 meshdir / URDF 的 filename 都相对它)。"""
    return _robot_desc_file(robot).parent


def parse_robot_desc(robot: str) -> tuple[dict, pathlib.Path]:
    """解析机器人的描述文件 -> (结构, mesh 基准目录)。"""
    f = _robot_desc_file(robot)
    if f.suffix.lower() == ".xml":
        return parse_mjcf(f), f.parent
    return parse_urdf(f), f.parent


def R_to_quat(R: np.ndarray) -> np.ndarray:
    """(F,3,3) 旋转矩阵 -> (F,4) 四元数 [x,y,z,w]。"""
    m = R
    F = m.shape[0]
    q = np.zeros((F, 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]

    # 分支 1: tr > 0
    s0 = tr > 0
    # 分支 2/3/4: 四个分量中最大的那个
    diag = np.stack([m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], axis=1)
    big = np.argmax(diag, axis=1)
    s1 = (tr <= 0) & (big == 0)
    s2 = (tr <= 0) & (big == 1)
    s3 = (tr <= 0) & (big == 2)

    if s0.any():
        sq = np.sqrt(tr[s0] + 1.0) * 2.0
        q[s0, 3] = 0.25 * sq
        q[s0, 0] = (m[s0, 2, 1] - m[s0, 1, 2]) / sq
        q[s0, 1] = (m[s0, 0, 2] - m[s0, 2, 0]) / sq
        q[s0, 2] = (m[s0, 1, 0] - m[s0, 0, 1]) / sq
    if s1.any():
        sq = np.sqrt(1.0 + m[s1, 0, 0] - m[s1, 1, 1] - m[s1, 2, 2]) * 2.0
        q[s1, 3] = (m[s1, 2, 1] - m[s1, 1, 2]) / sq
        q[s1, 0] = 0.25 * sq
        q[s1, 1] = (m[s1, 0, 1] + m[s1, 1, 0]) / sq
        q[s1, 2] = (m[s1, 0, 2] + m[s1, 2, 0]) / sq
    if s2.any():
        sq = np.sqrt(1.0 + m[s2, 1, 1] - m[s2, 0, 0] - m[s2, 2, 2]) * 2.0
        q[s2, 3] = (m[s2, 0, 2] - m[s2, 2, 0]) / sq
        q[s2, 0] = (m[s2, 0, 1] + m[s2, 1, 0]) / sq
        q[s2, 1] = 0.25 * sq
        q[s2, 2] = (m[s2, 1, 2] + m[s2, 2, 1]) / sq
    if s3.any():
        sq = np.sqrt(1.0 + m[s3, 2, 2] - m[s3, 0, 0] - m[s3, 1, 1]) * 2.0
        q[s3, 3] = (m[s3, 1, 0] - m[s3, 0, 1]) / sq
        q[s3, 0] = (m[s3, 0, 2] + m[s3, 2, 0]) / sq
        q[s3, 1] = (m[s3, 1, 2] + m[s3, 2, 1]) / sq
        q[s3, 2] = 0.25 * sq

    q /= (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    return q


# ---------------------------------------------------------------- 动作 / 重定向

_motion_cache: dict = {}


def load_motion(name: str) -> dict:
    """载入 BVH, 给出人体骨架 + 逐帧世界姿态 (与管线同坐标系)。"""
    if name in _motion_cache:
        return _motion_cache[name]
    path = MOTION_DIR / f"{name}.bvh"
    skeleton, animation = bvh_utils.load_bvh(str(path))
    frames = pose_utils.compute_global_poses_batch(
        skeleton, animation.local_transforms, BVH_TX)
    frames = np.asarray(frames)
    out = {
        "name": name,
        "jointNames": list(skeleton.joint_names),
        "parents": [int(p) for p in skeleton.parent_indices],
        "frames": frames,          # (F, J, 7)
        "numFrames": int(frames.shape[0]),
        "numJoints": int(frames.shape[1]),
    }
    _motion_cache[name] = out
    return out


def _smooth_mask_for_preset(mjcf: dict, preset: str) -> dict:
    """按关节名分组生成平滑滤波的 mask (键是机器人连杆名)。

    管线要求 mask 的键是**关节驱动的那个连杆**(和 NVIDIA 给 G1 的
    "left_shoulder_pitch_link" 同一口径)。
    """
    groups = {
        "none": lambda n: False,
        "knees": lambda n: "knee" in n,
        "hips": lambda n: "hip" in n,
        "legs": lambda n: ("knee" in n or "hip" in n),
        "all": lambda n: True,
    }
    match = groups.get(preset)
    if match is None:
        return {}
    masks = {}
    for j in mjcf["joints"]:
        if match(j["name"].lower()):
            masks.setdefault(j["body"], [1.0, 1.0, 1.0])
    return masks


def newton_body_frames(pipeline, root_tx: np.ndarray, angles: np.ndarray,
                       actuated: list[str]) -> dict:
    """用 **Newton 自己的批量 FK** 算每个 body 的世界变换。

    不要手写 MJCF 的 FK —— Newton 的语义和 MuJoCo 不一样:
    关节的旋转轴是在**父 body 的坐标系**里表达的, 而且关节旋转会**带走该 body 自身的位置**
    (实测: 只给 left_hip_pitch 0.5 rad, upper_leg_left 自身位置就变了 12.4 mm)。
    手写 FK 只能对上参考姿态(全零), 一有非零关节角就散架。
    """
    from newton._src.sim.ik.ik_common import eval_fk_batched

    model = pipeline.ik_model
    B = root_tx.shape[0]

    jq = np.zeros((B, model.joint_coord_count), dtype=np.float32)
    jd = np.zeros((B, model.joint_dof_count), dtype=np.float32)

    jt = model.joint_type.numpy()
    qstart = model.joint_q_start.numpy()
    free_idx = int(np.where(jt == int(newton.JointType.FREE))[0][0])
    # 自由关节 7 个坐标 = [px,py,pz, qx,qy,qz,qw]
    jq[:, qstart[free_idx]:qstart[free_idx] + 7] = np.asarray(root_tx, dtype=np.float32)

    joint_index = {newton_utils.get_name_from_label(l): i
                   for i, l in enumerate(model.joint_label)}
    for i, name in enumerate(actuated):
        ji = joint_index.get(name)
        if ji is None:
            continue
        jq[:, qstart[ji]] = angles[:, i]

    body_q = wp.empty((B, model.body_count), dtype=wp.transform)
    body_qd = wp.empty((B, model.body_count), dtype=wp.spatial_vector)
    eval_fk_batched(model,
                    wp.array2d(jq, dtype=wp.float32),
                    wp.array2d(jd, dtype=wp.float32),
                    body_q, body_qd)
    bq = body_q.numpy()

    names = [newton_utils.get_name_from_label(l) for l in model.body_label]
    return {n: bq[:, i] for i, n in enumerate(names)}


def _robot_paths(robot: str) -> tuple[pathlib.Path, dict]:
    """返回 (desc 目录, desc dict)。"""
    return _robot_desc_base(robot)



def retarget(robot: str, motion: str, params: dict) -> dict:
    """按参数重跑重定向, 返回鸭子逐帧世界姿态。"""
    from soma_retargeter.pipelines.soma_retargeting_pipeline import (
        SomaRetargetingPipeline,
    )

    entry = registry.get(robot)
    robot_root = pathlib.Path(entry.manifest_dir)

    # --- 现有配置 (磁盘) ---
    rel = entry.retarget_configs["soma"]
    retargeter_cfg = load_json(robot_root / rel)
    scaler_rel = retargeter_cfg["human_robot_scaler_config"]
    scaler_cfg = load_json(robot_root / scaler_rel)

    # --- 应用用户参数 ---
    disk_table = retargeter_cfg["ik_match_table"]          # 磁盘上(已调过权重的)那份
    mapping = {k: v["t_body"] for k, v in disk_table.items()}

    scale_spec = params.get("scale")
    if scale_spec is not None and scale_spec != "keep":
        new_scaler, info = gencfg.build_scaler_config(
            robot, mapping, "configurator", scale_spec)
        # scaler 配置必须落盘 (管线按相对路径读)
        web_name = f"_web_scaler_{robot}.json"
        (robot_root / "configs" / web_name).write_text(
            json.dumps(new_scaler, indent=2), encoding="utf-8")
        retargeter_cfg["human_robot_scaler_config"] = f"configs/{web_name}"
        scale_value = info["scale"]
    else:
        scale_value = scaler_cfg.get("human_scale_ratio")

    if params.get("mapping"):
        # 合并语义: 没提到的关节保留原映射; 值为空/None 的关节取消映射。
        # (早期版本直接把整个 mapping 替换掉, 传部分映射就会把 ik_match_table 清空 -> 500)
        gen_defaults = gencfg.load_json(gencfg.GENERATOR_CONFIG)["default_soma_weights"]
        for joint, link in params["mapping"].items():
            if not link:
                mapping.pop(joint, None)
            else:
                mapping[joint] = link
        table = {}
        for joint, link in mapping.items():
            w = (params.get("weights") or {}).get(joint)
            if w is None:
                d = disk_table.get(joint)
                w = ([d["t_weight"], d["r_weight"]] if d
                     else gen_defaults.get(joint, [1.0, 1.0]))
            table[joint] = {"t_body": link, "r_body": link,
                            "t_weight": float(w[0]), "r_weight": float(w[1])}
        retargeter_cfg["ik_match_table"] = table
    elif params.get("weights"):
        for joint, w in params["weights"].items():
            if joint in retargeter_cfg["ik_match_table"]:
                retargeter_cfg["ik_match_table"][joint]["t_weight"] = float(w[0])
                retargeter_cfg["ik_match_table"][joint]["r_weight"] = float(w[1])

    for key in ("ik_iterations", "joint_limit_weight", "smooth_joint_filter_weight",
                "enable_post_processing", "enable_contact_processing"):
        if key in params and params[key] is not None:
            retargeter_cfg[key] = params[key]

    # --- 平滑滤波的作用对象 (mask) ---
    # 管线里: 没有 'smooth_joint_filter_objective_body_masks' 时权重会被强制置 0
    # (soma_retargeting_pipeline.py: create_joint_coord_masks 之后那两行),
    # 所以光调权重是没用的, 必须给出要滤波的连杆。
    preset = params.get("smoothMask")
    if preset:
        mjcf_s, _ = parse_robot_desc(robot)
        masks = _smooth_mask_for_preset(mjcf_s, preset)
        if masks:
            retargeter_cfg["smooth_joint_filter_objective_body_masks"] = masks
        else:
            retargeter_cfg.pop("smooth_joint_filter_objective_body_masks", None)

    # --- 跑管线 ---
    skeleton, animation = bvh_utils.load_bvh(str(MOTION_DIR / f"{motion}.bvh"))
    pipeline = SomaRetargetingPipeline(skeleton, "soma", robot,
                                       retarget_config=retargeter_cfg)
    actuated = newton_utils.get_filtered_joint_names(
        pipeline.robot_builder, [newton.JointType.REVOLUTE])
    pipeline.clear()
    pipeline.add_input_motions([animation], [BVH_TX], True)
    buffers = pipeline.execute()
    buf = buffers[0]

    data = np.array([buf.get_data(i) for i in range(buf.num_frames)])
    root_pos = data[:, 0:3]
    root_quat = data[:, 3:7]
    angles = data[:, 7:]

    # --- FK 出每个 body 的世界姿态 (用 Newton 自己算, 保证和仿真器一致) ---
    mjcf, desc_dir = parse_robot_desc(robot)
    root_tx = np.concatenate([root_pos, root_quat], axis=1)
    world = newton_body_frames(pipeline, root_tx, angles, list(actuated))

    return {
        "robot": robot,
        "motion": motion,
        "scale": scale_value,
        "jointNames": list(actuated),
        "bodies": list(world.keys()),
        "frames": {name: np.asarray(v) for name, v in world.items()},
        "rootTx": root_tx,
        "numFrames": int(data.shape[0]),
        "csv": {
            "rootTranslate": (root_pos * 100.0).tolist(),
            "rootRotateEulerDeg": _quat_to_euler_xyz_deg(root_quat),
            "jointsDeg": np.rad2deg(angles).tolist(),
        },
        "mjcf": mjcf,
    }


def _quat_to_euler_xyz_deg(q: np.ndarray) -> list:
    """四元数 -> 欧拉角 xyz (度), 与 csv_utils.save_csv 一致。"""
    from scipy.spatial.transform import Rotation as R
    return R.from_quat(np.asarray(q)).as_euler("xyz", degrees=True).tolist()


# ---------------------------------------------------------------- HTTP

_bbox_cache: dict = {}


def _reference_bbox(robot: str) -> dict:
    """机器人在参考姿态(所有关节角 0)下的世界包围盒 —— 前端用它自动取景。"""
    if robot in _bbox_cache:
        return _bbox_cache[robot]
    import newton

    rb = pipeline_utils.create_robot_builder(robot)
    builder = newton.ModelBuilder()
    builder.add_world(rb, wp.transform_identity())
    model = builder.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    lo = model.shape_collision_aabb_lower.numpy()
    hi = model.shape_collision_aabb_upper.numpy()
    sb = model.shape_body.numpy()
    stf = model.shape_transform.numpy()
    bq = state.body_q.numpy()

    mn = np.full(3, np.inf)
    mx = np.full(3, -np.inf)
    for i in range(model.shape_count):
        bi = int(sb[i])
        if bi < 0:
            continue
        bt = wp.transform(*bq[bi])
        st = wp.transform(*stf[i])
        for cx in (lo[i][0], hi[i][0]):
            for cy in (lo[i][1], hi[i][1]):
                for cz in (lo[i][2], hi[i][2]):
                    p = wp.transform_point(wp.transform_multiply(bt, st), wp.vec3(cx, cy, cz))
                    mn = np.minimum(mn, np.array([p[0], p[1], p[2]]))
                    mx = np.maximum(mx, np.array([p[0], p[1], p[2]]))
    out = {"min": mn.tolist(), "max": mx.tolist(),
           "center": ((mn + mx) / 2).tolist(),
           "size": (mx - mn).tolist()}
    _bbox_cache[robot] = out
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass  # 安静点

    def _send(self, code, body: bytes, ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        body = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self._send(code, body)

    def _error(self, code, msg):
        self._json({"error": msg}, code)

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path in ("/", "/index.html"):
                return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path.startswith("/static/"):
                f = WEB / path[len("/static/"):]
                if not f.is_file():
                    return self._error(404, "not found")
                ctype = "text/javascript" if f.suffix == ".js" else "text/html"
                return self._send(200, f.read_bytes(), f"{ctype}; charset=utf-8")
            if path == "/api/meta":
                return self._json(self._meta())
            if path.startswith("/api/robot/"):
                return self._json(self._robot(path[len("/api/robot/"):]))
            if path.startswith("/api/mesh/"):
                return self._mesh(path[len("/api/mesh/"):])
            if path.startswith("/api/motion/"):
                return self._json(self._motion(path[len("/api/motion/"):]))
            return self._error(404, "not found")
        except Exception as exc:
            traceback.print_exc()
            return self._error(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/api/retarget":
            return self._error(404, "not found")
        try:
            n = int(self.headers.get("Content-Length", 0))
            params = json.loads(self.rfile.read(n) or b"{}")
            with _lock:
                result = retarget(params["robot"], params["motion"], params)
            return self._json(self._pack_result(result))
        except Exception as exc:
            traceback.print_exc()
            return self._error(500, f"{type(exc).__name__}: {exc}")

    # ---- 各接口 ----

    def _meta(self):
        robots = []
        for name in list_available_targets():
            try:
                entry = registry.get(name)
                mjcf_path, desc = _robot_paths(name)
                ret_cfg = load_json(pathlib.Path(entry.manifest_dir) / entry.retarget_configs["soma"])
                scaler = load_json(pathlib.Path(entry.manifest_dir) / ret_cfg["human_robot_scaler_config"])
                robots.append({
                    "name": name,
                    "scale": scaler.get("human_scale_ratio"),
                    "mapping": {k: v["t_body"] for k, v in ret_cfg["ik_match_table"].items()},
                    "weights": {k: [v["t_weight"], v["r_weight"]]
                                for k, v in ret_cfg["ik_match_table"].items()},
                    "ik_iterations": ret_cfg.get("ik_iterations"),
                    "joint_limit_weight": ret_cfg.get("joint_limit_weight"),
                    "smooth_joint_filter_weight": ret_cfg.get("smooth_joint_filter_weight"),
                    "enable_post_processing": ret_cfg.get("enable_post_processing"),
                    "enable_contact_processing": ret_cfg.get("enable_contact_processing"),
                })
            except Exception as exc:
                robots.append({"name": name, "error": str(exc)})
        motions = sorted(p.stem for p in MOTION_DIR.glob("*.bvh"))
        return {"robots": robots, "motions": motions}

    def _robot(self, name):
        mjcf, desc_dir = parse_robot_desc(name)
        # mesh 路径在 MJCF 里可能带 ".." (例如 meshdir="../meshes"), 浏览器会规范化 URL 里的
        # "..", 所以这里改成按索引取: 前端请求 /api/mesh/<robot>/<index>
        mesh_files = sorted({g["file"] for g in mjcf["geoms"]})
        for g in mjcf["geoms"]:
            g["meshIndex"] = mesh_files.index(g["file"])
        return {"name": name, "mjcf": mjcf, "meshes": mesh_files,
                "meshDir": desc_dir.name,
                "bbox": _reference_bbox(name)}

    def _mesh(self, rest):
        robot, idx = rest.split("/", 1)
        try:
            idx = int(idx)
        except ValueError:
            return self._error(400, "mesh index 必须是整数")
        mjcf, desc_dir = parse_robot_desc(robot)
        mesh_files = sorted({g["file"] for g in mjcf["geoms"]})
        if idx < 0 or idx >= len(mesh_files):
            return self._error(404, "mesh index 越界")
        f = (desc_dir / mesh_files[idx]).resolve()
        if not f.is_file():
            return self._error(404, "mesh file 不存在")
        return self._send(200, f.read_bytes(), "application/octet-stream")

    def _motion(self, name):
        m = load_motion(name)
        return self._json({
            "name": m["name"],
            "jointNames": m["jointNames"],
            "parents": m["parents"],
            "numFrames": m["numFrames"],
            "numJoints": m["numJoints"],
            "frames": np.round(m["frames"], 5).tolist(),
        })

    def _pack_result(self, result):
        return {
            "robot": result["robot"],
            "motion": result["motion"],
            "scale": result["scale"],
            "jointNames": result["jointNames"],
            "bodies": result["bodies"],
            "numFrames": result["numFrames"],
            "frames": {k: np.round(v, 5).tolist() for k, v in result["frames"].items()},
            "csv": result["csv"],
        }


def main():
    port = int(os.environ.get("SOMA_WEB_PORT", "8770"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"SOMA Retargeter Web 面板: http://127.0.0.1:{port}/")
    print("Ctrl-C 退出")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
        srv.server_close()


if __name__ == "__main__":
    main()
