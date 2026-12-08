"""Make a contact sheet from a video, so a rollout can be eyeballed in one image.

    python video_sheet.py <in.mp4> <out.png> [--cols 4] [--rows 2]
"""

from __future__ import annotations

import argparse

import imageio.v3 as iio
import mediapy
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=2)
    args = ap.parse_args()

    frames = iio.imread(args.video, plugin="FFMPEG")
    n = len(frames)
    h, w = frames.shape[1], frames.shape[2]
    print(f"{args.video}: {n} frames, {w}x{h}")

    idx = np.linspace(0, n - 1, args.cols * args.rows).astype(int)
    tiles = frames[idx]
    # black separator
    sep = 4
    tiles = tiles.reshape(args.rows, args.cols, h, w, 3)
    grid = np.zeros((args.rows * h + (args.rows - 1) * sep,
                     args.cols * w + (args.cols - 1) * sep, 3), dtype=np.uint8)
    for r in range(args.rows):
        for c in range(args.cols):
            y = r * (h + sep)
            x = c * (w + sep)
            grid[y:y + h, x:x + w] = tiles[r, c]
    mediapy.write_image(args.out, grid)
    print(f"wrote {args.out}  frames {idx.tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
