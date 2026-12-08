"""对比 IK / 后处理相关旋钮对「脚落地质量」的影响。

用 web 面板的 API 改参数重跑, 量的还是脚的轨迹:
  - 支撑脚高度标准差 (越小越好 —— 真落地应该几乎不变)
  - 最低脚高度 (相对参考姿态 ankle 高 38.5 mm 的偏移)
  - 双脚高度差 (步态对不对)

用法:
    uv run python -I D:/duck/setup/probe_foot_knobs.py [动作名]
"""
import json
import sys
import urllib.request

import numpy as np

URL = "http://127.0.0.1:8770/api/retarget"
ANkle_REF_Z = 0.0385   # 参考姿态下 ankle_left 的高度 (m)


def retarget(body):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def stats(d):
    fl = np.array(d["frames"]["ankle_left"])[:, 2]
    fr = np.array(d["frames"]["ankle_right"])[:, 2]
    both = np.stack([fl, fr], axis=1)
    support = both.min(axis=1)
    is_sup = np.abs(both - support[:, None]) < 1e-4
    sup = np.array([both[i][is_sup[i]].mean() for i in range(len(both)) if is_sup[i].any()])
    return {
        "支撑脚高度std(mm)": sup.std() * 1000,
        "支撑脚高度漂移(mm)": (sup.mean() - ANkle_REF_Z) * 1000,
        "支撑脚高度范围(mm)": (sup.max() - sup.min()) * 1000,
        "双脚高度差(mm)": np.abs(fl - fr).mean() * 1000,
    }


def main() -> int:
    motion = sys.argv[1] if len(sys.argv) > 1 else "Neutral_walk_forward_002__A057"
    base = {"robot": "microduck", "motion": motion, "scale": "keep"}

    cases = [
        ("基线", {}),
        ("关掉后处理", {"enable_post_processing": False}),
        ("关掉接触检测", {"enable_contact_processing": False}),
        ("后处理+接触都关", {"enable_post_processing": False,
                              "enable_contact_processing": False}),
        ("限位权重 10->40", {"joint_limit_weight": 40.0}),
        ("限位权重 10->1", {"joint_limit_weight": 1.0}),
        ("迭代 24->60", {"ik_iterations": 60}),
        ("迭代 24->8", {"ik_iterations": 8}),
        ("平滑滤波 0->20", {"smooth_joint_filter_weight": 20.0}),
        ("LeftFoot 权重 30->100", {"weights": {"LeftFoot": [100.0, 2.0],
                                              "RightFoot": [100.0, 2.0]}}),
        ("LeftFoot 权重 30->8", {"weights": {"LeftFoot": [8.0, 2.0],
                                            "RightFoot": [8.0, 2.0]}}),
    ]

    rows = []
    for name, over in cases:
        d = retarget({**base, **over})
        s = stats(d)
        rows.append((name, s))
        print(f"[OK] {name:24s} 支撑脚std={s['支撑脚高度std(mm)']:6.2f}mm  "
              f"漂移={s['支撑脚高度漂移(mm)']:+7.2f}mm  "
              f"范围={s['支撑脚高度范围(mm)']:6.2f}mm  "
              f"双脚差={s['双脚高度差(mm)']:6.2f}mm")

    print()
    best = min(rows, key=lambda r: r[1]["支撑脚高度std(mm)"])
    print(f"支撑脚最稳的方案: {best[0]}  (std={best[1]['支撑脚高度std(mm)']:.2f} mm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
