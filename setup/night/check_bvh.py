"""用 workspace 自己的 tools/bvh.py 验证导出的 BVH 能不能被 retargeter 链路吃下去。

检查:
  - 能不能解析, 关节名有没有被 BVH_ALIASES 映射成 retargeter 的规范名
  - 单位对不对 (米, 不该被当成厘米再缩放)
  - 骨盆高度、足底高度是否合理 (脚应该贴地)
"""

import sys
from pathlib import Path

import numpy as np

TOOLS = Path(r"D:\duck\share\microduck-rl-workspace\tools")
sys.path.insert(0, str(TOOLS))

from bvh import load_bvh  # noqa: E402

CANON = {
    "pelvis", "neck", "head",
    "l_hip", "r_hip", "l_shoulder", "r_shoulder",
    "l_foot", "r_foot", "l_toe", "r_toe",
}


def check(path: str) -> dict:
    pos, rot, fps, names = load_bvh(path)
    n = len(names)
    idx = {name: i for i, name in enumerate(names)}

    pelvis = pos[:, idx["pelvis"]] if "pelvis" in idx else None
    l_foot = pos[:, idx["l_foot"]] if "l_foot" in idx else None
    r_foot = pos[:, idx["r_foot"]] if "r_foot" in idx else None
    l_toe = pos[:, idx["l_toe"]] if "l_toe" in idx else None
    head = pos[:, idx["head"]] if "head" in idx else None

    info = {
        "file": Path(path).name,
        "frames": pos.shape[0],
        "joints": n,
        "fps": round(fps, 2),
        "names": names,
        "canonical_present": sorted(set(names) & CANON),
        "canonical_missing": sorted(CANON - set(names)),
        "pelvis_height_mean": round(float(pelvis[:, 1].mean()), 3) if pelvis is not None else None,
        "pelvis_to_head": round(float(np.linalg.norm(head - pelvis, axis=-1).mean()), 3)
        if head is not None and pelvis is not None else None,
    }
    if l_foot is not None and r_foot is not None:
        ground = np.minimum(l_foot[:, 1], r_foot[:, 1])
        info["foot_min_y"] = round(float(ground.min()), 4)
        info["foot_max_y"] = round(float(ground.max()), 4)
        # 脚底应该基本贴地: 最低点接近 0
        info["foot_on_ground"] = bool(abs(ground.min()) < 0.02)
    if l_toe is not None:
        info["toe_min_y"] = round(float(l_toe[:, 1].min()), 4)
    return info


def main() -> None:
    import argparse
    import glob

    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh_dir", default=r"D:\duck\runs\hymotion\bvh")
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.bvh_dir) / "**" / "*.bvh"), recursive=True))
    print(f"{len(files)} bvh files in {args.bvh_dir}")
    for f in files[: args.limit]:
        info = check(f)
        for k, v in info.items():
            print(f"  {k}: {v}")
        print()


if __name__ == "__main__":
    main()
