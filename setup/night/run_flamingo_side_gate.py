"""Run the flamingo per-side gate on a checkpoint of the current run.

Scheduled every 40 minutes during the night, so a policy that has latched onto
one side is seen while there is still budget to spend on it — instead of at the
end of the night, the way the HD-1910 flamingo of 2026-12-08 was found.

Which checkpoint it measures is decided by the LADDER, not by "whatever is
newest": the other session measures v1's training trajectory at 800 / 1800 /
2800 / 3600 / 4499 iterations with this same gate, and the early-stop decision
compares v2 against v1 AT THE SAME ITERATION COUNTS. Comparing v2 at it 600
with v1 at it 800 would be comparing two different policies. So:

* the first ladder point whose checkpoint exists and has not been measured yet
  wins (the ladder fills up in order);
* when the ladder has no pending point, the newest checkpoint that has not been
  measured yet is measured instead, so the signal keeps coming.

Two files come out of it:

* `flamingo_v2_trajectory.json` — the ladder points in the same shape as the
  other session's `flamingo_v1_trajectory.json`, so the two can be compared
  point by point;
* `flamingo_side_gate_history.jsonl` — every measurement, with the run it came
  from, so nothing is measured twice and nothing is lost.

The gate exits 0 on PASS and 1 on FAIL; the scheduled task keeps running
either way, because the next run may fix it.
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PYTHON = r"D:\duck\repos\microduck_rl\.venv\Scripts\python.exe"
GATE = r"D:\duck\share\tools\flamingo_side_gate.py"
RL = Path(r"D:\duck\repos\microduck_rl")
EXPERIMENTS = ("flamingocyclehard_flat_hd1910", "flamingocyclehard_flat")
TASK = "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910"
OUT = Path(r"D:\duck\share\flamingo_side_gate.json")
TRAJECTORY = Path(r"D:\duck\share\flamingo_v2_trajectory.json")
HISTORY = Path(r"D:\duck\share\flamingo_side_gate_history.jsonl")
LOG = Path(r"D:\duck\logs\night\flamingo_side_gate.log")

# The checkpoint lookup lives with the other session's measurement helpers:
# a resumed run writes into a NEW directory, so the checkpoint of an
# iteration is not always in the directory the run is writing to now.
sys.path.insert(0, r"D:\duck\runs")
from flamingo_measure import find_checkpoint  # noqa: E402

#: The iteration counts the other session measures v1 at. The comparison is
#: only fair at the same iteration, so these are measured in this order. The
#: first four are extra: they answer "is v2 ahead yet?" long before it 800,
#: which is when the question otherwise stays open.
POINTS = (100, 300, 500, 700, 800, 1800, 2800, 3600, 4499)


def iteration_of(checkpoint: Path) -> int | None:
    import re
    m = re.search(r"model_(\d+)\.pt$", checkpoint.name)
    return int(m.group(1)) if m else None


def newest_checkpoint(run_dir: Path) -> Path | None:
    """The newest checkpoint that is not being written right now."""
    ckpts = sorted(run_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    for ckpt in reversed(ckpts):
        if ckpt.stat().st_size > 0 and time.time() - ckpt.stat().st_mtime > 30:
            return ckpt
    return None


def newest_run_dir() -> Path | None:
    for exp in EXPERIMENTS:
        root = RL / "logs" / "rsl_rl" / exp
        if not root.is_dir():
            continue
        runs = [d for d in root.iterdir() if d.is_dir()]
        if not runs:
            continue
        runs.sort(key=lambda d: d.stat().st_mtime)
        return runs[-1]
    return None


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def history() -> list[dict]:
    """Every measurement that was made, oldest first."""
    rows: list[dict] = []
    if not HISTORY.is_file():
        return rows
    for line in HISTORY.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def pick_checkpoint(run_dir: Path, rows: list[dict]) -> tuple[Path | None, str | None]:
    """The checkpoint to measure next, and why that one."""
    # The history is the single source of truth for "already measured": the
    # ladder file is only an output, and losing it must not make the gate
    # measure the same checkpoint twice.
    #
    # Matched by ITERATION, not by run directory: the run was resumed at 13:08
    # and writes into a new directory now, so the it500/700/800 points measured
    # before the restart are the same points as the ones after it. Matching by
    # directory would measure them all over again.
    measured_iters = {r.get("iteration") for r in rows}
    measured_iters.discard(None)

    # 1. the next ladder point that exists and has not been measured
    for point in POINTS:
        ckpt = find_checkpoint(run_dir, point)
        if ckpt is not None and point not in measured_iters:
            return ckpt, "ladder"

    # 2. otherwise the newest checkpoint that has not been measured yet
    ckpts = sorted(run_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    for ckpt in reversed(ckpts):
        if ckpt.stat().st_size == 0:
            continue
        if time.time() - ckpt.stat().st_mtime <= 30:
            continue
        if iteration_of(ckpt) in measured_iters:
            continue
        return ckpt, "newest"
    return None, None


def record(run_dir: Path, checkpoint: Path, kind: str, verdict: dict) -> None:
    """Append the measurement to the history and to the ladder file."""
    sides = verdict.get("sides") or {}
    right = sides.get("right_stance") or {}
    left = sides.get("left_stance") or {}
    row = {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "iteration": verdict.get("iteration"),
        "kind": kind,
        "best_mean_mm": verdict.get("best_mean_mm"),
        "worst_mean_mm": verdict.get("worst_mean_mm"),
        "right_stance_mean_mm": right.get("mean_mm"),
        "left_stance_mean_mm": left.get("mean_mm"),
        "right_rel_mean_mm": right.get("rel_mean_mm"),
        "left_rel_mean_mm": left.get("rel_mean_mm"),
        "right_max_mm": right.get("max_mm"),
        "left_max_mm": left.get("max_mm"),
        "passed": verdict.get("passed"),
    }
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if kind == "ladder":
        trajectory = load_json(TRAJECTORY, {})
        if trajectory.get("run_dir") != str(run_dir):
            trajectory = {"run_dir": str(run_dir), "points": {}}
        trajectory.setdefault("points", {})[str(verdict.get("iteration"))] = {
            "best_mean_mm": row["best_mean_mm"],
            "worst_mean_mm": row["worst_mean_mm"],
            "right_stance_mean_mm": row["right_stance_mean_mm"],
            "left_stance_mean_mm": row["left_stance_mean_mm"],
            "right_rel_mean_mm": row["right_rel_mean_mm"],
            "left_rel_mean_mm": row["left_rel_mean_mm"],
            "right_max_mm": row["right_max_mm"],
            "left_max_mm": row["left_max_mm"],
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint),
            "measured_at": row["measured_at"],
        }
        TRAJECTORY.write_text(json.dumps(trajectory, ensure_ascii=False, indent=2),
                              encoding="utf-8")


def main() -> int:
    run_dir = newest_run_dir()
    if run_dir is None:
        print("no flamingo run directory yet")
        return 3
    rows = history()
    checkpoint, kind = pick_checkpoint(run_dir, rows)
    if checkpoint is None:
        print(f"no new checkpoint in {run_dir} — nothing to measure")
        return 0
    print(f"measuring {checkpoint.name} ({kind})")
    argv = [PYTHON, GATE, "--task", TASK, "--checkpoint", str(checkpoint),
            "--json", str(OUT)]
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"\n==== gate {run_dir} ({kind}) ====\n")
        fh.flush()
        proc = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT)
    verdict = load_json(OUT, {})
    if verdict.get("checkpoint"):
        record(run_dir, checkpoint, kind, verdict)
    print(f"gate exit {proc.returncode}: it {verdict.get('iteration')} · "
          f"best {verdict.get('best_mean_mm')} mm, "
          f"worst {verdict.get('worst_mean_mm')} mm, "
          f"passed={verdict.get('passed')}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
