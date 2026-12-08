"""端到端对比: int4 和 int8 生成的动作, 是不是还照样听提示词的话。

文本嵌入层面的余弦低不等于动作就废了 —— 扩散模型对条件的微小扰动本来就敏感,
真正要看的是动作的"语义特征"有没有保住:
  - 向前走   -> 根节点水平位移
  - 转身     -> 根节点偏航角变化
  - 站起来   -> 骨盆高度变化
  - 挥手     -> 右手腕的水平摆动幅度
  - 中文提示 -> 和英文"向前走"是不是同一类
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\duck\share\microduck-rl-workspace\tools")

from bvh import load_bvh  # noqa: E402

PROMPTS = [
    "a person walks forward steadily at a normal pace",
    "a person walks forward and turns left halfway",
    "a person stands up from a squatting position",
    "a person waves with the right hand while standing",
    "一个人向前走",
]


def metrics(path: Path) -> dict:
    pos, rot, fps, names = load_bvh(path)
    idx = {n: i for i, n in enumerate(names)}
    pelvis = pos[:, idx["pelvis"]]
    l_hand = pos[:, idx["l_hand"]] if "l_hand" in idx else None
    r_hand = pos[:, idx["r_hand"]] if "r_hand" in idx else None

    # 根节点的偏航角: 从世界旋转矩阵里取
    yaw = np.arctan2(rot[:, idx["pelvis"], 1, 0], rot[:, idx["pelvis"], 0, 0])
    yaw = np.unwrap(yaw)

    horiz = np.linalg.norm(pelvis[:, [0, 2]] - pelvis[0, [0, 2]], axis=1)

    out = {
        "root_travel_m": round(float(horiz[-1]), 3),
        "root_yaw_change_deg": round(float(np.degrees(yaw[-1] - yaw[0])), 1),
        "pelvis_height_range_m": round(float(pelvis[:, 1].max() - pelvis[:, 1].min()), 3),
        "pelvis_height_start": round(float(pelvis[0, 1]), 3),
    }
    if r_hand is not None:
        out["r_hand_x_span_m"] = round(float(r_hand[:, 0].max() - r_hand[:, 0].min()), 3)
        out["r_hand_speed_m_s"] = round(
            float(np.linalg.norm(np.diff(r_hand, axis=0), axis=1).mean() * fps), 2
        )
    if l_hand is not None:
        out["l_hand_x_span_m"] = round(float(l_hand[:, 0].max() - l_hand[:, 0].min()), 3)
    return out


def main() -> None:
    a_dir = Path(r"D:\duck\runs\hymotion\bvh")
    b_dir = Path(r"D:\duck\runs\hymotion\bvh_int8")

    keys = [
        "root_travel_m", "root_yaw_change_deg", "pelvis_height_range_m",
        "r_hand_x_span_m", "l_hand_x_span_m",
    ]
    for i, prompt in enumerate(PROMPTS):
        fa = a_dir / f"{i:08d}_000.bvh"
        fb = b_dir / f"{i:08d}_000.bvh"
        if not fa.exists() or not fb.exists():
            print(f"[{i}] 缺文件: {fa.exists()} {fb.exists()}")
            continue
        ma, mb = metrics(fa), metrics(fb)
        print(f"[{i}] {prompt}")
        for k in keys:
            if k in ma and k in mb:
                flag = "" if abs(ma[k] - mb[k]) < 0.25 * max(1.0, abs(mb[k])) else "   <-- 差得多"
                print(f"     {k:<26} int4={ma[k]:>9}   int8={mb[k]:>9}{flag}")
        print()


if __name__ == "__main__":
    main()
