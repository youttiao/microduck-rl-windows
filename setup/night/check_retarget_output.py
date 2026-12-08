"""体检 SOMA Retargeter 输出的 CSV:关节限位饱和、根高度、速度上限、NaN 检查。

用法:
    uv run python D:/duck/setup/check_retarget_output.py <CSV目录> <机器人MJCF路径>
"""
import csv
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def load_limits(mjcf: Path) -> dict[str, tuple[float, float]]:
    """从 MJCF 里读出每个关节的限位 (度)。"""
    root = ET.parse(mjcf).getroot()
    limits = {}
    for body in root.iter("body"):
        for joint in body.findall("joint"):
            name = joint.get("name")
            rng = joint.get("range")
            if name and rng:
                lo, hi = (float(v) for v in rng.split())
                limits[name] = (math.degrees(lo), math.degrees(hi))
    return limits


def read_csv(path: Path) -> tuple[list[str], list[list[float]]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], [[float(v) for v in r] for r in rows[1:] if r]


def main() -> int:
    csv_dir = Path(sys.argv[1])
    mjcf = Path(sys.argv[2])
    limits = load_limits(mjcf)
    fps = 120.0

    files = sorted(csv_dir.glob("*.csv"))
    if not files:
        print(f"[ERROR] {csv_dir} 里没有 CSV")
        return 1

    worst_sat = {}
    root_z_all, max_joint_vel, max_root_speed = [], 0.0, 0.0
    nan_files = []

    for path in files:
        header, rows = read_csv(path)
        if any(math.isnan(v) or math.isinf(v) for r in rows for v in r):
            nan_files.append(path.name)
        idx = {n: i for i, n in enumerate(header)}

        # 关节限位饱和
        for jname, (lo, hi) in limits.items():
            if jname not in idx:
                continue
            col = [r[idx[jname]] for r in rows]
            sat = sum(1 for v in col if v <= lo + 0.5 or v >= hi - 0.5)
            pct = 100.0 * sat / len(col)
            if pct > worst_sat.get(jname, (-1, 0))[0]:
                worst_sat[jname] = (pct, path.name)

        # 根高度 (CSV 用厘米)
        root_z_all += [r[idx["root_translateZ"]] for r in rows]

        # 关节角速度 (度/秒)
        for jname, i in idx.items():
            if jname.startswith("root_") or jname == "Frame":
                continue
            col = [r[i] for r in rows]
            v = max(abs(col[k + 1] - col[k]) * fps for k in range(len(col) - 1))
            max_joint_vel = max(max_joint_vel, v)

        # 根平移速度 (厘米/秒)
        for c in ("root_translateX", "root_translateY"):
            col = [r[idx[c]] for r in rows]
            v = max(abs(col[k + 1] - col[k]) * fps for k in range(len(col) - 1))
            max_root_speed = max(max_root_speed, v)

    print(f"=== {csv_dir.name} : {len(files)} 个 CSV ===")
    print(f"根高度 root_translateZ (cm):  min={min(root_z_all):.2f}  max={max(root_z_all):.2f}")
    print(f"最大关节角速度: {max_joint_vel:.1f} deg/s   (120 FPS 下每帧 {max_joint_vel/fps:.2f} deg)")
    print(f"最大根平移速度: {max_root_speed:.1f} cm/s")
    print(f"含 NaN/Inf 的文件: {nan_files if nan_files else '无'}")

    print("\n=== 关节限位饱和 (≥0.5deg 算贴限位) ===")
    if not worst_sat:
        print("  (没有可比对的关节)")
    for jname, (pct, fname) in sorted(worst_sat.items(), key=lambda kv: -kv[1][0]):
        lo, hi = limits[jname]
        flag = "  <-- 长期贴限位" if pct > 5 else ""
        print(f"  {jname:22s} 限位[{lo:7.1f}, {hi:7.1f}]  饱和 {pct:5.2f}%  ({fname}){flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
