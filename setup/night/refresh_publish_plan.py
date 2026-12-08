"""Refresh the publish plan and the handover after the night's exports.

The queue exports each finished policy's ONNX into `logs/night/onnx/`. The
publish plan and the handover are the two files the publishing session reads,
and they have to name the ONNX that actually exists — so they are regenerated
whenever they are stale.

    python D:\\duck\\setup\\refresh_publish_plan.py

Both tools read the night's state from disk (queue file + log directory + ONNX
directory), so this is safe to run at any time.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

DUCK = Path("D:/duck")
PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
TOOLS = DUCK / "share" / "tools"


def run(script: str, out: Path) -> int:
    argv = [str(PYTHON), str(TOOLS / script), "--json", str(out)]
    print(" ".join(argv))
    proc = subprocess.run(argv, cwd=str(DUCK / "share" / "tools"))
    return proc.returncode


def main() -> int:
    plan = run("night_publish_plan.py", DUCK / "share" / "night_publish_plan.json")
    handover = run("night_publish_handover.py", DUCK / "share" / "night_publish_handover.json")
    return plan or handover


if __name__ == "__main__":
    sys.exit(main())
