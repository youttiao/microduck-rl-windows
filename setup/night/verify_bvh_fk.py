"""交叉验证: 用 HY-Motion 自己的 FK (simple_lbs) 从 npz 算关节位置,
再和导出的 BVH (用 workspace 的 tools/bvh.py 读) 的位置对比。

两边一致 -> BVH 导出忠实于模型; 不一致 -> 导出器有 bug。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\duck\src\HY-Motion-1.0")
sys.path.insert(0, r"D:\duck\share\microduck-rl-workspace\tools")

from bvh import load_bvh  # noqa: E402
from hymotion.pipeline.body_model import batch_rodrigues, load_model_data, simple_lbs  # noqa: E402

ASSETS = Path(r"D:\duck\src\HY-Motion-1.0\scripts\gradio\static\assets\dump_wooden")

# SMPL-H -> BVH 关节名 (和 smplh_to_bvh.py 一致)
MAP = [
    (0, "Hips"), (3, "Spine"), (6, "Spine1"), (9, "Spine2"), (12, "Neck"), (15, "Head"),
    (13, "LeftShoulder"), (16, "LeftArm"), (18, "LeftForeArm"), (20, "LeftHand"),
    (14, "RightShoulder"), (17, "RightArm"), (19, "RightForeArm"), (21, "RightHand"),
    (1, "LeftUpLeg"), (4, "LeftLeg"), (7, "LeftFoot"), (10, "LeftToeBase"),
    (2, "RightUpLeg"), (5, "RightLeg"), (8, "RightFoot"), (11, "RightToeBase"),
]
BVH_ALIAS = {
    "Hips": "pelvis", "Neck": "neck", "Head": "head",
    "LeftUpLeg": "l_hip", "RightUpLeg": "r_hip",
    "LeftArm": "l_shoulder", "RightArm": "r_shoulder",
    "LeftFoot": "l_foot", "RightFoot": "r_foot",
    "LeftToeBase": "l_toe", "RightToeBase": "r_toe",
}


def main() -> None:
    npz_path = sys.argv[1] if len(sys.argv) > 1 else r"D:\duck\runs\hymotion\int4\00000000_000.npz"
    bvh_path = sys.argv[2] if len(sys.argv) > 2 else r"D:\duck\runs\hymotion\bvh\00000000_000.bvh"

    model = load_model_data(ASSETS)
    parents = model["parents"]
    j_template = model["j_template"].astype(np.float64)

    d = np.load(npz_path)
    poses = np.asarray(d["poses"], dtype=np.float64)
    trans = np.asarray(d["trans"], dtype=np.float64)
    root_aa = np.asarray(d["Rh"], dtype=np.float64)
    n_frames = poses.shape[0]

    # 模型自己的 FK: 根变换 = 静止位置 + 根旋转; 子关节 = 父变换 @ 子局部变换
    import torch

    rot_root = batch_rodrigues(torch.from_numpy(root_aa)).numpy()  # (F,3,3)
    rel_joints = j_template.copy()
    rel_joints[1:] = j_template[1:] - j_template[parents[1:]]
    root_pos = trans + np.einsum("fij,j->fi", rot_root, j_template[0])

    # 逐关节算世界位置 (只算 BVH 用到的那 22 个)
    rot_world = {}
    world = {}
    for idx, name in MAP:
        if idx == 0:
            rot_world[name] = rot_root
            world[name] = root_pos
            continue
        r = batch_rodrigues(torch.from_numpy(poses[:, idx * 3 : idx * 3 + 3])).numpy()
        p = int(parents[idx])
        parent_bvh = next(n for i, n in MAP if i == p)
        off = j_template[idx] - j_template[p]
        world[name] = world[parent_bvh] + np.einsum("fij,j->fi", rot_world[parent_bvh], off)
        rot_world[name] = np.einsum("fij,fjk->fik", rot_world[parent_bvh], r)

    # BVH 那边
    pos, _, fps, names = load_bvh(bvh_path)
    inv = {n: i for i, n in enumerate(names)}

    print(f"{Path(npz_path).name}  frames={n_frames}  fps={fps}")
    print(f"{'joint':<16}{'model y (mean)':>16}{'bvh y (mean)':>15}{'max |dpos| (mm)':>18}")
    worst = 0.0
    for idx, name in MAP:
        canon = BVH_ALIAS.get(name, name)
        if canon not in inv:
            continue
        m = world[name]
        b = pos[:, inv[canon]]
        d = np.abs(m - b).max() * 1000
        worst = max(worst, d)
        print(f"{name:<16}{m[:,1].mean():>16.4f}{b[:,1].mean():>15.4f}{d:>18.2f}")
    print(f"\nworst joint position error: {worst:.2f} mm")

    # 顺便看看脚相对地面的高度 (模型自己的口径)
    for name in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"):
        m = world[name]
        print(f"  {name:<14} y range {m[:,1].min():.4f} .. {m[:,1].max():.4f}")


if __name__ == "__main__":
    main()
