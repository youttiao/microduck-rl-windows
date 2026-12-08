"""验证 SOMA Web 面板的「重算」路径: 改参数后结果确实变了, 且没有 500。

用法:
    uv run python -I D:/duck/setup/check_web_api.py [动作名]
"""
import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np

URL = "http://127.0.0.1:8770/api/retarget"


def retarget(body, timeout=900):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), time.time() - t0, None
    except urllib.error.HTTPError as e:
        return None, time.time() - t0, f"HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}"
    except Exception as e:
        return None, time.time() - t0, f"{type(e).__name__}: {e}"


def main() -> int:
    motion = sys.argv[1] if len(sys.argv) > 1 else "high_jump_R_001__A277"
    base = {"robot": "microduck", "motion": motion, "scale": "keep"}
    fails = 0

    def check(name, body, expect_change=None, ref=None):
        nonlocal fails
        d, dt, err = retarget(body)
        if err:
            print(f"[FAIL] {name}: {err}")
            fails += 1
            return None
        j = np.array(d["csv"]["jointsDeg"])
        msg = f"[OK  ] {name}: {d['numFrames']} 帧, {dt:.1f}s, scale={d['scale']:.5f}"
        if ref is not None and expect_change is not None:
            delta = float(np.abs(j[:, expect_change] - ref[:, expect_change]).max())
            msg += f", 关节{expect_change} 最大变化={delta:.3f} deg"
            if delta < 1e-6:
                msg += "  <-- 参数没生效!"
                fails += 1
        print(msg)
        return j

    j0 = check("基线 (scale=keep)", base)
    if j0 is None:
        return 1

    check("改权重 LeftLeg/RightLeg -> 0.2",
          {**base, "weights": {"LeftLeg": [0.2, 0.15], "RightLeg": [0.2, 0.15]}},
          expect_change=3, ref=j0)

    check("取消 Chest 映射",
          {**base, "mapping": {"Chest": None}},
          expect_change=5, ref=j0)

    check("Head 改映射 jaw_soft -> yaw_roll_motion",
          {**base, "mapping": {"Head": "yaw_roll_motion"}},
          expect_change=7, ref=j0)

    check("换缩放口径 pelvis",
          {**base, "scale": "pelvis"},
          expect_change=3, ref=j0)

    check("改迭代次数 24 -> 60",
          {**base, "ik_iterations": 60})

    check("关掉后处理",
          {**base, "enable_post_processing": False})

    print()
    print("全部通过" if fails == 0 else f"{fails} 项失败")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
