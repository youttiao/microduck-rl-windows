"""检查机器人 MJCF 的左右腿关节在世界系下是否镜像对称。

为什么关心这个: SOMA 的人体左右髋目标是左右对称的。如果机器人左右腿的同名关节在世界系下
轴向不一致, IK 用同一组权重追对称目标时就会有一侧被推到限位 —— 这是重定向"髋关节长期贴限位"
的一个可能成因。

方法: 自带一个只算位置/朝向的微型 FK, 然后用有限差分求每个关节的世界轴
      (微扰关节角, 看子连杆的朝向绕哪个轴转)。不依赖任何外部约定, 结果无歧义。

用法:
    uv run python -I D:/duck/setup/check_mjcf_symmetry.py <mjcf>
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


class Node:
    def __init__(self, name, pos, quat, parent):
        self.name = name
        self.pos = pos
        self.quat = quat
        self.parent = parent
        self.children = []
        self.joints = []   # (name, axis, type)


def parse(mjcf: Path):
    root = ET.parse(mjcf).getroot()
    world = Node("world", np.zeros(3), np.array([1.0, 0, 0, 0]), None)
    nodes = {"world": world}

    def walk(elem, parent: Node):
        for body in elem.findall("body"):
            name = body.get("name")
            pos = np.array([float(v) for v in body.get("pos", "0 0 0").split()])
            quat = np.array([float(v) for v in body.get("quat", "1 0 0 0").split()])
            node = Node(name, pos, quat, parent)
            parent.children.append(node)
            nodes[name] = node
            for j in body.findall("joint"):
                jn = j.get("name")
                if not jn or j.get("type") == "free":
                    continue
                ax = np.array([float(v) for v in j.get("axis", "0 0 1").split()])
                node.joints.append((jn, ax, j.get("type", "hinge")))
            walk(body, node)

    wb = root.find("worldbody")
    walk(wb if wb is not None else root, world)
    return nodes


def fk(nodes, angles: dict[str, float]):
    """返回 {body_name: (position, rotation_matrix)}"""
    out = {}

    def rec(node: Node):
        if node.parent is None:
            p, R = np.zeros(3), np.eye(3)
        else:
            pp, RR = out[node.parent.name]
            R = RR @ quat_to_mat(node.quat)
            p = pp + RR @ node.pos
        # 依次施加本 body 上的关节 (MJCF 里一个 body 最多一个活动关节)
        for jn, ax, jt in node.joints:
            a = angles.get(jn, 0.0)
            R = R @ axis_angle_to_mat(ax, a)
        out[node.name] = (p, R)
        for c in node.children:
            rec(c)

    rec(nodes["world"])
    return out


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1
                else "assets/robotics/pollen/microduck/desc/microduck.xml")
    nodes = parse(path)

    # 每个关节 -> 它驱动的子 body (MJCF: body 内的关节驱动该 body 相对于其父 body 的运动)
    joints = {}
    for name, node in nodes.items():
        for jn, ax, jt in node.joints:
            joints[jn] = (name, ax, node.parent.name if node.parent else "world")

    base = fk(nodes, {})
    eps = np.deg2rad(1.0)

    world_axis = {}
    for jn, (bname, ax, pname) in joints.items():
        pert = fk(nodes, {jn: eps})
        R0 = base[bname][1]
        R1 = pert[bname][1]
        dR = R1 @ R0.T
        w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        n = np.linalg.norm(w)
        world_axis[jn] = w / n if n > 1e-9 else np.zeros(3)

    print(f"=== {path.name}: 左右腿关节的世界轴 (有限差分 FK) ===")
    pairs = [("left_hip_yaw", "right_hip_yaw"), ("left_hip_roll", "right_hip_roll"),
             ("left_hip_pitch", "right_hip_pitch"), ("left_knee", "right_knee"),
             ("left_ankle", "right_ankle")]
    print(f"{'左关节':16s} {'世界轴':26s} {'右关节':16s} {'世界轴':26s} 镜像?")
    all_ok = True
    for l, r in pairs:
        if l not in world_axis or r not in world_axis:
            continue
        a, b = world_axis[l], world_axis[r]
        mirror_a = np.array([-a[0], a[1], a[2]])   # 绕 Y 轴翻面
        ok = np.allclose(mirror_a, b, atol=2e-2) or np.allclose(-mirror_a, b, atol=2e-2)
        all_ok &= ok
        print(f"{l:16s} {str(np.round(a, 3)):26s} {r:16s} {str(np.round(b, 3)):26s} "
              f"{'YES' if ok else '*** NO ***'}")
    print()
    print("结论:", "左右腿关节轴世界系下镜像对称" if all_ok
          else "左右腿关节轴世界系下 **不对称** —— SOMA 的对称髋目标会不对称地映射到两侧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
