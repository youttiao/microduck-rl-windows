"""测哪些旋钮能压掉「关节角单帧跳变」。

背景: MicroDuck 的重定向结果里, 膝/髋 pitch 偶尔会在限位上卡住好几帧, 然后一帧跳到另一边
      (实测 right_knee 连续 7 帧 +90.00° 然后一帧跳到 -3.4°, 单帧跳变 93.4°)。
      这种孤立跳变会让策略学到 jerk。

量什么: 所有关节里最大的单帧跳变, 以及 >30 度/帧 的帧数占比。

用法:
    uv run python -I D:/duck/setup/probe_joint_jitter.py [动作名]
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


def jitter(d):
    J = np.array(d["csv"]["jointsDeg"])          # (F, N)
    D = np.abs(np.diff(J, axis=0))               # 每帧变化
    big = D > 30.0
    return {
        "最大单帧跳变(度)": float(D.max()),
        ">30度/帧 的占比(%)": float(100.0 * big.sum() / D.size),
        "发生跳变的帧数": int((D.max(axis=1) > 30.0).sum()),
        "总帧数": int(J.shape[0]),
    }


def main() -> int:
    motion = sys.argv[1] if len(sys.argv) > 1 else "Neutral_walk_forward_002__A057"
    base = {"robot": "microduck", "motion": motion, "scale": "keep"}

    cases = [
        ("基线", {}),
        ("平滑滤波 0->5", {"smooth_joint_filter_weight": 5.0}),
        ("平滑滤波 0->20", {"smooth_joint_filter_weight": 20.0}),
        ("平滑滤波 0->60", {"smooth_joint_filter_weight": 60.0}),
        ("限位权重 10->1", {"joint_limit_weight": 1.0}),
        ("限位权重 10->3", {"joint_limit_weight": 3.0}),
        ("迭代 24->60", {"ik_iterations": 60}),
        ("迭代 24->120", {"ik_iterations": 120}),
        ("平滑20 + 限位1", {"smooth_joint_filter_weight": 20.0,
                           "joint_limit_weight": 1.0}),
        ("平滑20 + 迭代60", {"smooth_joint_filter_weight": 20.0,
                             "ik_iterations": 60}),
        ("平滑20 + 限位1 + 迭代60", {"smooth_joint_filter_weight": 20.0,
                                    "joint_limit_weight": 1.0,
                                    "ik_iterations": 60}),
    ]

    for name, over in cases:
        d = retarget({**base, **over})
        s = jitter(d)
        print(f"[OK] {name:26s} 最大跳变={s['最大单帧跳变(度)']:7.2f}  "
              f">30度/帧占比={s['>30度/帧 的占比(%)']:6.3f}%  "
              f"跳变帧数={s['发生跳变的帧数']:4d}/{s['总帧数']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
