#!/usr/bin/env python3
"""Render one flamingo checkpoint as a clip a person can actually read.

The renderer takes ONE twist, so a flamingo needs two: stand on the right foot,
then stand on the left foot.  Two clips are rendered and put back to back, so
one file shows both sides -- and both clips start from the HOME pose (both feet
on the floor), which is the situation the robot is in when the daemon writes
the posture flag.  "It starts with both feet on the ground" is the complaint,
and this is the clip that answers it.

    python render_flamingo_stages.py --checkpoint <model_300.pt> --out clip.mp4

Also used by the training-preview pusher, so the numbers and the clip always
come from the same checkpoint.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DUCK = Path("D:/duck")
RL = DUCK / "repos" / "microduck_rl"
SIM = DUCK / "repos" / "microduck-sim"
RL_PY = RL / ".venv" / "Scripts" / "python.exe"
RENDER = SIM / ".venv" / "Scripts" / "render-policy.exe"
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"
ONNXDIR = DUCK / "logs" / "night" / "onnx" / "traj"

#: The two stances, in the order the clip shows them.  side +1 keeps the RIGHT
#: foot down (the LEFT foot swings), -1 is the mirror.
STAGES = ((1, "right-stance"), (-1, "left-stance"))


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def export_onnx(checkpoint: Path, out: Path) -> bool:
    """Export on the CPU: the GPU is carrying the training run."""
    if out.is_file() and out.stat().st_size > 0:
        stamp(f"the ONNX is already there: {out.name}")
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
    code = subprocess.run(
        [str(RL_PY), "scripts/export.py", TASK, "--checkpoint-file", str(checkpoint),
         "--onnx-file", str(out), "--num-envs", "1", "--device", "cpu"],
        cwd=str(RL), capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=1800, env=env)
    if code.returncode != 0:
        stamp(f"export failed: {(code.stdout + code.stderr)[-600:]}")
        return False
    return out.is_file()


def render_stage(onnx: Path, out: Path, side: int, seconds: float, fps: int) -> bool:
    cmd = [str(RENDER), "--onnx", str(onnx), "--out", str(out), "--task-id", TASK,
           "--install-class", "b", "--servos", "hd1910", "--twist", f"1,{side},0",
           "--duration-s", str(seconds), "--fps", str(fps)]
    stamp("render: " + " ".join(cmd))
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})
    code = subprocess.run(cmd, cwd=str(SIM), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=3600, env=env)
    if code.returncode != 0 or not out.is_file():
        stamp(f"the render failed ({code.returncode}): "
              f"{((code.stdout or '') + (code.stderr or ''))[-600:]}")
        return False
    stamp(f"{out.name}: {out.stat().st_size // 1024} KB")
    return True


def concat(parts: list[Path], out: Path, fps: int) -> bool:
    """Put the stages back to back, in time."""
    try:
        import imageio.v3 as iio
        import numpy as np
    except ImportError as exc:
        stamp(f"imageio is not available ({exc})")
        return False
    frames: list = []
    for part in parts:
        try:
            frames.extend(list(iio.imiter(part)))
        except Exception as exc:  # noqa: BLE001 - a decoder problem is fatal here
            stamp(f"could not read {part.name}: {exc}")
            return False
    if not frames:
        stamp("no frames")
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(out), np.stack(frames), fps=fps)
    stamp(f"wrote {out} ({out.stat().st_size // 1024} KB, {len(frames)} frames)")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args(argv)

    onnx = args.onnx
    if onnx is None:
        if not args.checkpoint:
            stamp("give --checkpoint or --onnx")
            return 2
        iteration = args.checkpoint.stem.split("_")[-1]
        onnx = ONNXDIR / f"{args.checkpoint.parent.name.split('_')[-1]}-it{iteration}.onnx"
        if not export_onnx(args.checkpoint, onnx):
            return 1
    elif not onnx.is_file():
        stamp(f"{onnx} does not exist")
        return 2

    work = args.out.parent / "_stages"
    work.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    for side, label in STAGES:
        part = work / f"{label}.mp4"
        if not render_stage(onnx, part, side, args.seconds, args.fps):
            return 1
        parts.append(part)

    if not concat(parts, args.out, args.fps):
        # A single stage is better than nothing.
        fallback = parts[0]
        if fallback.is_file():
            fallback.replace(args.out)
            stamp(f"could not join the stages -- kept the first one as {args.out.name}")
            return 0
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
