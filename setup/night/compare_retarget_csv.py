"""对比 SOMA Retargeter 本地输出与仓库自带参考 CSV 的数值差异。

用法:
    uv run python D:/duck/setup/compare_retarget_csv.py <本地输出目录> <参考CSV目录>
"""
import csv
import sys
from pathlib import Path


def load_csv(path: Path) -> tuple[list[str], list[list[float]]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    body = [[float(v) for v in r] for r in rows[1:] if r]
    return header, body


def compare(mine: Path, ref: Path) -> tuple[bool, str]:
    h_mine, b_mine = load_csv(mine)
    h_ref, b_ref = load_csv(ref)

    if h_mine != h_ref:
        only_mine = [c for c in h_mine if c not in h_ref]
        only_ref = [c for c in h_ref if c not in h_mine]
        return False, f"表头不一致 (本地多: {only_mine} / 参考多: {only_ref})"

    if len(b_mine) != len(b_ref):
        return False, f"帧数不一致: 本地 {len(b_mine)} vs 参考 {len(b_ref)}"

    max_abs = 0.0
    sum_abs = 0.0
    n = 0
    for r_mine, r_ref in zip(b_mine, b_ref):
        for v_mine, v_ref in zip(r_mine, r_ref):
            d = abs(v_mine - v_ref)
            max_abs = max(max_abs, d)
            sum_abs += d
            n += 1
    mean_abs = sum_abs / n if n else 0.0
    ok = max_abs < 1e-3
    return ok, f"max|Δ|={max_abs:.6g}  mean|Δ|={mean_abs:.6g}  ({len(b_mine)} 帧 × {len(h_mine)} 列)"


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    mine_dir = Path(sys.argv[1])
    ref_dir = Path(sys.argv[2])

    refs = sorted(ref_dir.glob("*.csv"))
    if not refs:
        print(f"[ERROR] 参考目录没有 CSV: {ref_dir}")
        return 1

    all_ok = True
    for ref in refs:
        mine = mine_dir / ref.name
        if not mine.exists():
            print(f"[MISS] {ref.name}: 本地缺少对应文件")
            all_ok = False
            continue
        ok, msg = compare(mine, ref)
        all_ok &= ok
        print(f"[{'OK  ' if ok else 'DIFF'}] {ref.name}: {msg}")

    print()
    print("=== 全部一致 ===" if all_ok else "=== 存在差异 ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
