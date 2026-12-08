#!/usr/bin/env python3
"""Zoom on the head and draw the predicted orange vertices over the screenshot.

    python D:\\duck\\share\\tools\\probe_browser_projection_zoom.py <slug> <frame> <shot.png>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from probe_browser_projection import quat_to_mat  # noqa: E402

REPLAY = Path("D:/duck/repos/microduck-platform/app/static/replay")
OUT = Path("D:/duck/share/replay_shots")


def main() -> int:
    slug, frame = sys.argv[1], int(sys.argv[2])
    shot = Image.open(Path(sys.argv[3])).convert("RGB")

    scene = json.loads((REPLAY / "scene-walk.json").read_text(encoding="utf-8"))
    doc = json.loads((REPLAY / f"{slug}.json").read_text(encoding="utf-8"))
    poses = np.fromfile(REPLAY / doc["poseFile"], dtype="<f4").reshape(
        doc["frames"], doc["bodies"], 7
    )
    vertices = np.fromfile(REPLAY / scene["meshFile"], dtype="<f4",
                           count=scene["vertexCount"] * 3).reshape(-1, 3)

    world = []
    for geom in scene["geoms"]:
        mesh = scene["meshes"][geom["mesh"]]
        verts = vertices[mesh["vertexOffset"]:mesh["vertexOffset"] + mesh["vertexCount"]]
        body_pos = poses[frame, geom["body"], 0:3].astype(np.float64)
        body_mat = quat_to_mat(poses[frame, geom["body"], 3:7])
        geom_mat = quat_to_mat(np.asarray(geom["quat"], dtype=np.float64))
        geom_pos = np.asarray(geom["pos"], dtype=np.float64)
        world.append(body_pos + (verts @ geom_mat.T + geom_pos) @ body_mat.T)
    points = np.concatenate(world)

    cam = doc["camera"]
    forward = np.asarray(cam["forward"], dtype=np.float64)
    lookat = np.array([poses[frame, 1, 0], poses[frame, 1, 1], cam["lookat_z"]], dtype=np.float64)
    position = lookat - forward * float(cam["distance"])
    width, height = shot.size
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    true_up = np.cross(right, forward)
    rel = points - position
    depth = rel @ forward
    focal = (height / 2) / np.tan(np.radians(cam["fovy"]) / 2)
    px = width / 2 + (rel @ right) / depth * focal
    py = height / 2 - (rel @ true_up) / depth * focal

    box = (740, 270, 1020, 470)
    zoom = 4
    crop = shot.crop(box).resize(((box[2] - box[0]) * zoom, (box[3] - box[1]) * zoom), Image.LANCZOS)
    draw = ImageDraw.Draw(crop)
    for x, y in zip(px, py):
        if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            cx, cy = (x - box[0]) * zoom, (y - box[1]) * zoom
            draw.point((cx, cy), fill=(0, 255, 120))
    out = OUT / f"zoom-{slug}-{frame:03d}.png"
    crop.save(out)
    print(out)
    print(f"all mesh vertices: predicted x {px.min():.1f}-{px.max():.1f}  y {py.min():.1f}-{py.max():.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
