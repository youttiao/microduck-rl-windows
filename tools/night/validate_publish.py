#!/usr/bin/env python3
"""Dry-run `publish_from_run.py` over every finished night-queue job.

There is no Hugging Face token on this machine, so nothing can be uploaded. `--dry-run` builds the
repo locally and stops, which is enough to prove each policy is publishable: it resolves the task,
picks the install class, computes the phase period, checks the run was TRAINED at that period,
validates the ONNX and runs the manifest through the real robot's decode rules.

    python D:\\duck\\share\\tools\\validate_publish.py
    python D:\\duck\\share\\tools\\validate_publish.py --json out.json

`--render-preview` is deliberately NOT passed: it needs the `microduck-sim` checkout, which is not
on this machine.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

DUCK = Path("D:/duck")
STATE = DUCK / "share" / "night_state.json"
PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
SCRIPT = DUCK / "repos" / "microduck_rl" / "scripts" / "publish_from_run.py"

WARNING = re.compile(r"WARNING|error:", re.I)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    jobs = json.loads(STATE.read_text(encoding="utf-8")).get("jobs", {})
    done = sorted((tid, rec) for tid, rec in jobs.items() if rec.get("status") == "done")
    if not done:
        print("no finished jobs", file=sys.stderr)
        return 2

    rows = []
    for task_id, rec in done:
        run_dir = rec.get("run_dir")
        repo = f"youttiao/{rec.get('repo')}"
        cmd = [str(PYTHON), str(SCRIPT), run_dir, "--repo", repo, "--dry-run"]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        out = (proc.stdout or "") + (proc.stderr or "")
        warnings = [ln.strip() for ln in out.splitlines() if WARNING.search(ln)]
        wrote = next((ln.split("dry run: wrote ", 1)[1].strip()
                      for ln in out.splitlines() if "dry run: wrote " in ln), None)
        period = next((ln.split("period has to be ", 1)[1].strip()
                       for ln in out.splitlines() if "period has to be " in ln), None)
        rows.append({
            "family": rec.get("family"), "task_id": task_id, "repo": repo,
            "exit": proc.returncode, "period": period, "wrote": wrote,
            "warnings": warnings, "ok": proc.returncode == 0 and not warnings,
        })
        print(f"{'ok  ' if rows[-1]['ok'] else 'CHECK'} {rec.get('family'):<32} "
              f"period {period or '-':<12} {wrote or proc.returncode}")
        for w in warnings:
            print(f"        {w}")

    bad = [r for r in rows if not r["ok"]]
    print()
    print(f"{len(rows)} runs dry-run · {len(rows) - len(bad)} clean · {len(bad)} needing a look")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
