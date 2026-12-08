"""Mid-training gate: does the policy lift BOTH feet, or only the one it found?

Tonight's HD-1910 flamingo finished at 05:57 and the one-sided failure was
only measured at 06:13 — five and a half hours after the run started, and
after the whole 4500-iteration budget was spent. The other session's probe at
it 800 had already shown it (the left side sat at 5.8 mm). This gate makes
that visible while the run is still going: it exports the newest checkpoint
and drives the policy through the scripted command, then reports the swing
foot's height PER SIDE.

    python flamingo_side_gate.py --task <task> --checkpoint <model.pt> \
        --json <out.json>

It reads the newest checkpoint of a run directory if --checkpoint is not
given:

    python flamingo_side_gate.py --task <task> --run-dir <run dir> --json <out.json>

Thresholds (the release gate's spirit, applied to both sides):
  * the better side must clear the floor by 60 mm on average;
  * the worse side must clear it by 25 mm on average;
  * at most 25% of the one-foot frames may have the swing foot on the floor.

PASS means "both sides lift"; FAIL means "one side is stuck" — and a stuck
side at this point in the run is a reason to stop, not to keep paying for
GPU hours.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

RL = Path(r"D:\duck\repos\microduck_rl")
PYTHON = RL / ".venv" / "Scripts" / "python.exe"
SCRIPT = Path(r"D:\duck\runs\script_flamingo_command.py")
SCRIPT_JSON = Path(r"D:\duck\runs\script_right_stand_left_stand.json")

GOOD_SIDE_MM = 60.0
WEAK_SIDE_MM = 25.0
MAX_DOWN_FRAC = 0.25

LINE = re.compile(
    r"^\s*(\d+)\s+([\d.]+)\s+\[([-+]?[\d.]+),([-+]?[\d.]+)\]\s+([-+]?[\d.]+)\s+"
    r"([-+]?[\d.]+)\s+(\d)/(\d)\s+([-+]?[\d.]+)\s*/\s*([-+]?[\d.]+)\s*$")


def iteration_of(checkpoint: Path) -> int | None:
    """The iteration a checkpoint holds: `model_1800.pt` -> 1800."""
    m = re.search(r"model_(\d+)\.pt$", checkpoint.name)
    return int(m.group(1)) if m else None


def newest_checkpoint(run_dir: Path) -> Path | None:
    """The newest checkpoint that is not being written right now."""
    ckpts = sorted(run_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    for ckpt in reversed(ckpts):
        if ckpt.stat().st_size > 0:
            import time
            if time.time() - ckpt.stat().st_mtime > 30:
                return ckpt
    return None


def export_onnx(task: str, checkpoint: Path, out: Path) -> bool:
    """Export on the CPU, on purpose.

    This gate runs BESIDE a training job: the card is already carrying two
    4096-environment runs (13.0 of 16.3 GB measured), and a second CUDA
    context plus the export would be the thing that kills the training run
    instead of the thing that measures it. The export is a small MLP — on the
    CPU it costs a couple of seconds and touches no VRAM.
    """
    code = subprocess.run(
        [str(PYTHON), "scripts/export.py", task, "--checkpoint-file", str(checkpoint),
         "--onnx-file", str(out), "--num-envs", "1", "--device", "cpu"],
        cwd=str(RL), capture_output=True, text=True, timeout=1200)
    if code.returncode != 0:
        print("export failed:", (code.stdout + code.stderr)[-1500:])
    return code.returncode == 0 and out.is_file()


def run_scripted(task: str, onnx: Path) -> list[dict]:
    code = subprocess.run(
        [str(PYTHON), str(SCRIPT), "--task", task, "--onnx", str(onnx),
         "--script-file", str(SCRIPT_JSON), "--spawn-standing", "--every", "5"],
        capture_output=True, text=True, timeout=2400)
    if code.returncode != 0:
        print("scripted command failed:", (code.stdout + code.stderr)[-1500:])
        return []
    frames = []
    for line in code.stdout.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        frames.append({
            "step": int(m.group(1)), "t": float(m.group(2)),
            "flag": float(m.group(3)), "side": float(m.group(4)),
            "alpha": float(m.group(5)), "roll": float(m.group(6)),
            "left_down": int(m.group(7)), "right_down": int(m.group(8)),
            "left_mm": float(m.group(9)), "right_mm": float(m.group(10)),
        })
    return frames


def measure(frames: list[dict]) -> dict:
    """Per side: how high the swing foot gets while that side is commanded.

    Two numbers per side, because they answer different questions:

    * `mean_mm` — the swing foot's height ABOVE THE FLOOR (the absolute site
      height). The other session's clean instrument reports the height RELATIVE
      to the stance foot, so `rel_mean_mm` is computed here as well: the two
      frames carry both feet's heights, so the difference is available without
      another measurement.
    * `rel_mean_mm` — the swing foot's height above the STANCE foot, which is
      the "how high is it off the ground" number that cannot be inflated by the
      duck hopping with both feet in the air.

    `stance_down_frac` is the fraction of frames the stance foot was in
    contact with the ground: a duck that is airborne the whole time cannot
    fake a high swing foot with a stance foot that stays down.
    """
    out: dict = {}
    for side, swing_is_left, stance_is_left in ((1.0, True, False),
                                                (-1.0, False, True)):
        rows = [f for f in frames
                if f["flag"] > 0.5 and abs(f["side"] - side) < 0.5 and f["alpha"] > 0.6]
        if not rows:
            out["right_stance" if side > 0 else "left_stance"] = {"frames": 0}
            continue
        heights = [f["left_mm"] if swing_is_left else f["right_mm"] for f in rows]
        stance_heights = [f["right_mm"] if swing_is_left else f["left_mm"] for f in rows]
        stance_down = [f["left_down"] if stance_is_left else f["right_down"] for f in rows]
        rel = [h - s for h, s in zip(heights, stance_heights)]
        good = [h for h in heights if h >= GOOD_SIDE_MM]
        out["right_stance" if side > 0 else "left_stance"] = {
            "frames": len(rows),
            "mean_mm": round(sum(heights) / len(heights), 1),
            "max_mm": round(max(heights), 1),
            "min_mm": round(min(heights), 1),
            "rel_mean_mm": round(sum(rel) / len(rel), 1),
            "rel_max_mm": round(max(rel), 1),
            "rel_min_mm": round(min(rel), 1),
            "stance_mean_mm": round(sum(stance_heights) / len(stance_heights), 1),
            "frac_above_60mm": round(len(good) / len(heights), 3),
            "stance_down_frac": round(sum(stance_down) / len(stance_down), 3),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--label", default=None)
    args = ap.parse_args(argv)

    checkpoint = args.checkpoint
    if checkpoint is None:
        if args.run_dir is None:
            print("give --checkpoint or --run-dir")
            return 2
        checkpoint = newest_checkpoint(args.run_dir)
        if checkpoint is None:
            print(f"no usable checkpoint in {args.run_dir}")
            return 3
    print(f"checkpoint: {checkpoint}")

    with tempfile.TemporaryDirectory() as tmp:
        onnx = Path(tmp) / f"{args.task}.onnx"
        if not export_onnx(args.task, checkpoint, onnx):
            return 4
        frames = run_scripted(args.task, onnx)

    if not frames:
        print("no frames parsed from the scripted command")
        return 5

    sides = measure(frames)
    right = sides.get("right_stance", {})
    left = sides.get("left_stance", {})
    means = [s.get("mean_mm") for s in (right, left) if s.get("frames")]
    best = max(means) if means else 0.0
    worst = min(means) if means else 0.0
    down_fracs = [s.get("frac_above_60mm", 0.0) for s in (right, left) if s.get("frames")]
    checks = {
        "best side mean >= 60 mm": best >= GOOD_SIDE_MM,
        "worst side mean >= 25 mm": worst >= WEAK_SIDE_MM,
        "swing foot clear most of the time": all(f >= 1 - MAX_DOWN_FRAC for f in down_fracs),
    }
    passed = all(checks.values())
    out = {
        "label": args.label or args.task,
        "task": args.task,
        "checkpoint": str(checkpoint),
        "iteration": iteration_of(checkpoint),
        "sides": sides,
        "best_mean_mm": best,
        "worst_mean_mm": worst,
        "checks": checks,
        "passed": passed,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        print(f"wrote {args.json}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
