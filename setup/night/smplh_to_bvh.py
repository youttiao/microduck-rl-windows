"""HY-Motion 的输出 (SMPL-H npz) -> BVH, 接进 microduck 的 retargeter 链路。

soma-retargeter 吃的是 BVH, 而 HY-Motion 出的是 SMPL-H 的 npz (poses / trans / Rh),
中间缺这一段。

关节名用 CMU / LAFAN1 那套拼法 (Hips / LeftUpLeg / LeftFoot / LeftToeBase ...),
因为 workspace 里的 tools/bvh.py 有 BVH_ALIASES 表, 正好认这些名字:
    Hips->pelvis  LeftUpLeg->l_hip  LeftArm->l_shoulder  LeftFoot->l_foot
    LeftToeBase->l_toe  Neck->neck  Head->head  ...

手指关节不导出 (retargeter 用不上, 少 30 个关节少一半噪声)。

用法:
  python smplh_to_bvh.py --npz a.npz --out a.bvh
  python smplh_to_bvh.py --npz_dir D:/duck/runs/hymotion/int4 --out_dir D:/duck/runs/hymotion/bvh
  python smplh_to_bvh.py --npz_dir ... --out_dir ... --root-yaw-deg 180
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

# HY-Motion 的骨骼资源 (木偶模型), 里面是 SMPL-H 的父子关系和静止姿势的关节位置
DEFAULT_MODEL_ASSETS = r"D:\duck\src\HY-Motion-1.0\scripts\gradio\static\assets\dump_wooden"

# SMPL-H 关节下标 -> (BVH 关节名, 父关节的 BVH 名)
# 手指 (22..51) 不导出。
SMPLH_TO_BVH = [
    (0,  "Hips",         None),
    (3,  "Spine",        "Hips"),
    (6,  "Spine1",       "Spine"),
    (9,  "Spine2",       "Spine1"),
    (12, "Neck",         "Spine2"),
    (15, "Head",         "Neck"),
    (13, "LeftShoulder", "Spine2"),
    (16, "LeftArm",      "LeftShoulder"),
    (18, "LeftForeArm",  "LeftArm"),
    (20, "LeftHand",     "LeftForeArm"),
    (14, "RightShoulder", "Spine2"),
    (17, "RightArm",     "RightShoulder"),
    (19, "RightForeArm", "RightArm"),
    (21, "RightHand",    "RightForeArm"),
    (1,  "LeftUpLeg",    "Hips"),
    (4,  "LeftLeg",      "LeftUpLeg"),
    (7,  "LeftFoot",     "LeftLeg"),
    (10, "LeftToeBase",  "LeftFoot"),
    (2,  "RightUpLeg",   "Hips"),
    (5,  "RightLeg",     "RightUpLeg"),
    (8,  "RightFoot",    "RightLeg"),
    (11, "RightToeBase", "RightFoot"),
]

ROOT_NAME = "Hips"
FPS = 30.0


def load_skeleton(model_assets: str):
    """读木偶模型里的 SMPL-H 父子关系和静止关节位置。"""
    base = Path(model_assets)
    parents = np.frombuffer((base / "kintree.bin").read_bytes(), dtype=np.int32)
    j_template = np.frombuffer((base / "j_template.bin").read_bytes(), dtype=np.float32).reshape(-1, 3)
    return parents, j_template.astype(np.float64)


def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """(N,3) axis-angle -> (N,3,3) 旋转矩阵。"""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    theta = np.where(theta < 1e-8, 1e-8, theta)
    k = aa / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    t = theta[..., 0]
    c, s = np.cos(t), np.sin(t)
    C = 1.0 - c
    R = np.empty(aa.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = kx * kx * C + c
    R[..., 0, 1] = kx * ky * C - kz * s
    R[..., 0, 2] = kx * kz * C + ky * s
    R[..., 1, 0] = ky * kx * C + kz * s
    R[..., 1, 1] = ky * ky * C + c
    R[..., 1, 2] = ky * kz * C - kx * s
    R[..., 2, 0] = kz * kx * C - ky * s
    R[..., 2, 1] = kz * ky * C + kx * s
    R[..., 2, 2] = kz * kz * C + c
    return R


def matrix_to_euler_xyz(R: np.ndarray) -> np.ndarray:
    """(N,3,3) -> (N,3) 的 (X, Y, Z) 欧拉角 (弧度), 满足 R = Rx(a) @ Ry(b) @ Rz(c)。

    和 workspace 的 tools/bvh.py 一致: 那边是 local = local @ R_channel,
    通道按列出的顺序左乘, 所以 Xrotation Yrotation Zrotation 对应 Rx·Ry·Rz。

    由 Rx·Ry·Rz 展开:
        R[0,2] =  sin(b)
        R[0,0] = cos(b)cos(c)   R[0,1] = -cos(b)sin(c)
        R[1,2] = -sin(a)cos(b)   R[2,2] = cos(a)cos(b)
    """
    b = np.arcsin(np.clip(R[..., 0, 2], -1.0, 1.0))
    c = np.arctan2(-R[..., 0, 1], R[..., 0, 0])
    a = np.arctan2(-R[..., 1, 2], R[..., 2, 2])
    # 万向锁 (cos(b) = 0) 时 a 没有意义, 把 a 归零, 让 c 兜住
    degenerate = np.abs(np.cos(b)) < 1e-6
    if np.any(degenerate):
        sb = np.where(degenerate, np.sign(np.sin(b)), 0.0)
        c = np.where(degenerate, np.arctan2(sb * R[..., 1, 0], R[..., 1, 1]), c)
        a = np.where(degenerate, 0.0, a)
    out = np.stack([a, b, c], axis=-1)
    out = (out + np.pi) % (2 * np.pi) - np.pi
    return out


def rotation_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def npz_to_bvh(
    npz_path: str,
    out_path: str,
    model_assets: str = DEFAULT_MODEL_ASSETS,
    root_yaw_deg: float = 0.0,
    scale: float = 1.0,
) -> dict:
    parents, j_template = load_skeleton(model_assets)
    data = np.load(npz_path, allow_pickle=False)
    poses = np.asarray(data["poses"], dtype=np.float64)   # (F, 156) 52 关节 axis-angle, 局部
    trans = np.asarray(data["trans"], dtype=np.float64)   # (F, 3)   根平移
    root_aa = np.asarray(data["Rh"], dtype=np.float64)     # (F, 3)   根旋转
    n_frames = poses.shape[0]

    names = [name for _, name, _ in SMPLH_TO_BVH]
    smpl_idx = [i for i, _, _ in SMPLH_TO_BVH]
    parent_of = {name: parent for _, name, parent in SMPLH_TO_BVH}

    # 静止偏移: 子关节相对父关节的位移 (BVH 里就是 OFFSET)
    offsets = {}
    for idx, name, parent_name in SMPLH_TO_BVH:
        if parent_name is None:
            offsets[name] = np.zeros(3)
            continue
        p_smpl = next(i for i, n, _ in SMPLH_TO_BVH if n == parent_name)
        offsets[name] = j_template[idx] - j_template[p_smpl]

    # 每帧旋转
    euler = {}
    root_R = None
    for idx, name, _ in SMPLH_TO_BVH:
        if name == ROOT_NAME:
            R = axis_angle_to_matrix(root_aa)
            root_R = R
        else:
            R = axis_angle_to_matrix(poses[:, idx * 3 : idx * 3 + 3])
        euler[name] = matrix_to_euler_xyz(R)

    # 根的世界位置: 模型里顶点是 trans + (根旋转作用在静止关节位置上), 所以骨盆位置是
    # trans + R_root @ j_template[0]。漏掉这个旋转的话, 根一俯仰骨盆就会差十几厘米。
    root_pos = trans + np.einsum("fij,j->fi", root_R, j_template[0])

    yaw = np.deg2rad(root_yaw_deg)
    if abs(yaw) > 1e-9:
        Ry = rotation_y(yaw)
        root_pos = root_pos @ Ry.T
        for name in names:
            if name == ROOT_NAME:
                euler[name] = (euler[name] @ Ry.T) % (2 * np.pi) - np.pi
            else:
                euler[name] = (euler[name] @ Ry.T) % (2 * np.pi) - np.pi

    if abs(scale - 1.0) > 1e-9:
        root_pos = root_pos * scale
        for name in names:
            offsets[name] = offsets[name] * scale

    # 写文件
    lines = ["HIERARCHY"]
    children = {}
    for _, name, parent_name in SMPLH_TO_BVH:
        children.setdefault(parent_name, []).append(name)

    def emit(name, parent_name, depth):
        pad = "  " * depth
        off = offsets[name]
        # 根节点必须写 ROOT (解析器按 ROOT 找根), 其余写 JOINT
        lines.append(f"{pad}{'ROOT' if parent_name is None else 'JOINT'} {name}")
        lines.append(f"{pad}{{")
        if parent_name is None:
            lines.append(f"{pad}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
            lines.append(
                f"{pad}  CHANNELS 6 Xposition Yposition Zposition "
                f"Xrotation Yrotation Zrotation"
            )
        else:
            lines.append(f"{pad}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
            lines.append(f"{pad}  CHANNELS 3 Xrotation Yrotation Zrotation")
        for child in children.get(name, []):
            emit(child, name, depth + 1)
        lines.append(f"{pad}}}")

    emit(ROOT_NAME, None, 1)
    lines.append("MOTION")
    lines.append(f"Frames: {n_frames}")
    lines.append(f"Frame Time: {1.0 / FPS:.8f}")

    for f in range(n_frames):
        vals = []
        p = root_pos[f]
        vals += [p[0], p[1], p[2]]
        vals += list(np.degrees(euler[ROOT_NAME][f]))
        for _, name, _ in SMPLH_TO_BVH:
            if name == ROOT_NAME:
                continue
            vals += list(np.degrees(euler[name][f]))
        lines.append(" ".join(f"{v:.6f}" for v in vals))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    return {
        "npz": npz_path,
        "bvh": out_path,
        "frames": n_frames,
        "joints": len(names),
        "root_height": float(root_pos[:, 1].mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="", help="单个 npz")
    ap.add_argument("--npz_dir", default="", help="目录 (递归找 *.npz)")
    ap.add_argument("--out", default="", help="单个输出 bvh")
    ap.add_argument("--out_dir", default="", help="输出目录")
    ap.add_argument("--model_assets", default=DEFAULT_MODEL_ASSETS)
    ap.add_argument("--root-yaw-deg", type=float, default=0.0,
                    help="给根节点额外加的偏航角 (度); 朝向不对时用 180")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    if args.npz:
        out = args.out or os.path.splitext(args.npz)[0] + ".bvh"
        info = npz_to_bvh(args.npz, out, args.model_assets, args.root_yaw_deg, args.scale)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    if args.npz_dir:
        out_dir = args.out_dir or args.npz_dir
        files = sorted(glob.glob(os.path.join(args.npz_dir, "**", "*.npz"), recursive=True))
        for f in files:
            rel = os.path.relpath(f, args.npz_dir)
            out = os.path.join(out_dir, os.path.splitext(rel)[0] + ".bvh")
            info = npz_to_bvh(f, out, args.model_assets, args.root_yaw_deg, args.scale)
            print(json.dumps(info, ensure_ascii=False))
        print(f"converted {len(files)} files -> {out_dir}")
        return

    ap.error("需要 --npz 或 --npz_dir")


if __name__ == "__main__":
    main()
