"""检查 MicroDuck 的 STL mesh 单位 (米还是毫米) —— 决定 web 面板要不要额外的缩放。

用法:
    uv run python -I D:/duck/setup/probe_stl_units.py <mesh目录> [文件名...]
"""
import pathlib
import re
import struct
import sys

import numpy as np


def load_stl(path: pathlib.Path):
    raw = path.read_bytes()
    if raw[:5].lower() == b"solid" and b"facet" in raw[:4000].lower():
        verts = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw.decode("utf-8", "ignore"))
        return np.array([[float(a), float(b), float(c)] for a, b, c in verts]), "ascii"
    n = struct.unpack("<I", raw[80:84])[0]
    arr = np.frombuffer(raw[84:84 + n * 50], dtype=np.uint8).reshape(n, 50)
    f = arr[:, 12:48].copy().view("<f4").reshape(n, 9)   # normal(3) + 3×vertex(3)
    return f[:, 3:12].reshape(-1, 3).astype(np.float64), "binary"


def main() -> int:
    root = pathlib.Path(sys.argv[1])
    names = sys.argv[2:] or ["trunk_base.stl", "ankle_left.stl", "xl330.stl", "right_shell.stl"]
    print(f"mesh 目录: {root}")
    for name in names:
        p = root / name
        if not p.is_file():
            print(f"  MISSING {name}")
            continue
        vs, kind = load_stl(p)
        if not len(vs):
            print(f"  {name}: 空")
            continue
        ext = vs.max(0) - vs.min(0)
        print(f"  {name:24s} {kind:6s} verts={len(vs):6d} bbox={np.round(ext, 4)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
