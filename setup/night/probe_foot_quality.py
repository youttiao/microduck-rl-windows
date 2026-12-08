"""对比不同 SOMA→机器人 映射下的「脚落地」质量。

背景: MicroDuck 的 hip_roll / hip_pitch 世界轴和名字对不上 (见 docs/soma-retargeter.md §6.3),
      当前映射会让支撑脚整体悬空 ~24 mm 并以 42 mm/s 蹭地 (同文档 §10)。
      这里用 web 面板的 API 换几组映射, 直接量脚的轨迹。

量什么:
  - 支撑脚高度标准差: 真落地的话应该接近 0
  - 最低脚高度: 越小越贴地 (鸭子脚底在 z≈0 附近)
  - 单脚高度差: 步态对不对

用法:
    uv run python -I D:/duck/setup/probe_foot_quality.py [动作名]
"""
import json
import sys
import urllib.request

import numpy as np

URL = "http://127.0.0.1:8770/api/retarget"


def retarget(body):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def foot_stats(d, left="ankle_left", right="ankle_right"):
    fl = np.array(d["frames"][left])[:, 2]
    fr = np.array(d["frames"][right])[:, 2]
    both = np.stack([fl, fr], axis=1)
    # 每帧: 低的那只脚 = 支撑脚候选
    support = both.min(axis=1)
    swing = both.max(axis=1)
    # 支撑脚: 高度接近当帧最低脚的那些帧
    is_support = np.abs(both - support[:, None]) < 1e-4
    sup_h = []
    for i in range(len(both)):
        vals = both[i][is_support[i]]
        if len(vals):
            sup_h.append(vals.mean())
    sup_h = np.array(sup_h)
    return {
        "最低脚高度均值(mm)": float(both.min(axis=1).mean() * 1000),
        "最低脚高度最小(mm)": float(both.min() * 1000),
        "支撑脚高度标准差(mm)": float(sup_h.std() * 1000),
        "支撑脚高度范围(mm)": float((sup_h.max() - sup_h.min()) * 1000),
        "双脚高度差均值(mm)": float(np.abs(fl - fr).mean() * 1000),
        "摆动脚最高(mm)": float(swing.max() * 1000),
    }


VARIANTS = {
    "A 当前映射 (LeftLeg→hip_l)": {
        "LeftLeg": "hip_l", "LeftShin": "leg", "LeftFoot": "ankle_left",
        "RightLeg": "hip_l_2", "RightShin": "leg_2", "RightFoot": "ankle_right",
    },
    "B LeftLeg→upper_leg_left": {
        "LeftLeg": "upper_leg_left", "LeftShin": "leg", "LeftFoot": "ankle_left",
        "RightLeg": "upper_leg_right", "RightShin": "leg_2", "RightFoot": "ankle_right",
    },
    "C 髋/小腿互换": {
        "LeftLeg": "upper_leg_left", "LeftShin": "hip_l", "LeftFoot": "ankle_left",
        "RightLeg": "upper_leg_right", "RightShin": "hip_l_2", "RightFoot": "ankle_right",
    },
    "D LeftLeg→yaw2roll (髋偏航连杆)": {
        "LeftLeg": "yaw2roll", "LeftShin": "leg", "LeftFoot": "ankle_left",
        "RightLeg": "bearing_roll", "RightShin": "leg_2", "RightFoot": "ankle_right",
    },
}


def main() -> int:
    motion = sys.argv[1] if len(sys.argv) > 1 else "Neutral_walk_forward_002__A057"
    base = {"robot": "microduck", "motion": motion, "scale": "keep"}
    rows = []
    for name, mapping in VARIANTS.items():
        d = retarget({**base, "mapping": mapping})
        s = foot_stats(d)
        rows.append((name, s))
        print(f"\n=== {name} ===")
        for k, v in s.items():
            print(f"    {k:22s} {v:8.2f}")
    print("\n" + "=" * 78)
    print(f"{'映射方案':34s} {'支撑脚高度std(mm)':>18s} {'最低脚高度(mm)':>16s} {'双脚高度差(mm)':>16s}")
    for name, s in rows:
        print(f"{name:34s} {s['支撑脚高度标准差(mm)']:18.2f} "
              f"{s['最低脚高度均值(mm)']:16.2f} {s['双脚高度差均值(mm)']:16.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
