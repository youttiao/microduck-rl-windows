#!/usr/bin/env python3
"""Smoke-train the next night's Rough families on the CPU.

The next night's queue carries five `-Rough` families -- the same duck on rough
ground, so no new plastic is needed.  A job that fails its smoke is skipped by
the queue with a line in the log, and the night loses the slot; better to find
that out now than at 23:00.

    python smoke_rough_families.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

RL = Path("D:/duck/repos/microduck_rl")
TRAIN = RL / ".venv" / "Scripts" / "train.exe"
LOGDIR = Path("D:/duck/runs/rough_smoke")

TASKS = [
    "Mjlab-GroundPick-Rough-MicroDuck-HD1910",
    "Mjlab-SitStand-Rough-MicroDuck-HD1910",
    "Mjlab-StandUp-Rough-MicroDuck-HD1910",
    "Mjlab-VelStand-Rough-MicroDuck-HD1910",
    "Mjlab-Velocity-Rough-MicroDuck-HD1910",
]


def main() -> int:
    LOGDIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    results = []
    for task in TASKS:
        log = LOGDIR / f"{task}.log"
        argv = [str(TRAIN), task, "--env.scene.num-envs", "64",
                "--agent.max_iterations", "5", "--agent.logger", "tensorboard"]
        started = time.time()
        try:
            done = subprocess.run(argv, cwd=str(RL), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=1800, env=env)
            code, out, err = done.returncode, done.stdout or "", done.stderr or ""
        except subprocess.TimeoutExpired:
            code, out, err = 124, "", "TIMEOUT"
        log.write_text(out + "\n=== STDERR ===\n" + err, encoding="utf-8")
        minutes = (time.time() - started) / 60.0
        tail = [line for line in out.strip().splitlines() if line.strip()][-3:]
        ok = code == 0
        results.append({"task": task, "exit": code, "minutes": round(minutes, 2),
                        "log": str(log)})
        print(f"[{'ok ' if ok else 'FAIL'}] {task}  exit={code}  {minutes:.1f} min")
        for line in tail:
            print("       " + line)
        if not ok:
            for line in (err or out).strip().splitlines()[-6:]:
                print("     ! " + line)

    Path("D:/duck/runs/rough_smoke_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    bad = [r for r in results if r["exit"] != 0]
    print(f"\n{len(results) - len(bad)}/{len(results)} 通过冒烟")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
