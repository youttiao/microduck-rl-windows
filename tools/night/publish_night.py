#!/usr/bin/env python3
"""Upload the finished night-queue policies to the Hugging Face Hub, publicly.

Runs `publish_from_run.py` for real (no `--dry-run`) with `--no-private`, because the site
discovers policies from PUBLIC Hub repos tagged `microduck`. Deliberately does NOT pass
`--render-preview`: that needs the `microduck-sim` checkout, which is not on this machine, and a
training-time replay must not be passed off as the canonical `media/preview.mp4`.

    python D:\\duck\\share\\tools\\publish_night.py --dry-run   # show what would run
    python D:\\duck\\share\\tools\\publish_night.py             # upload

A task that `validate_publish.py` already found unpublishable is skipped, not retried.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DUCK = Path("D:/duck")
STATE = DUCK / "share" / "night_state.json"
VALIDATION = DUCK / "share" / "publish_validation.json"
PYTHON = DUCK / "repos" / "microduck_rl" / ".venv" / "Scripts" / "python.exe"
SCRIPT = DUCK / "repos" / "microduck_rl" / "scripts" / "publish_from_run.py"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print the commands, upload nothing")
    ap.add_argument("--only", default=None, help="only this family")
    args = ap.parse_args(argv)

    jobs = json.loads(STATE.read_text(encoding="utf-8")).get("jobs", {})
    blocked: set[str] = set()
    if VALIDATION.is_file():
        blocked = {r["task_id"] for r in
                   json.loads(VALIDATION.read_text(encoding="utf-8")) if not r.get("ok")}

    todo = []
    for task_id, rec in sorted(jobs.items()):
        if rec.get("status") != "done":
            continue
        if task_id in blocked:
            print(f"skip  {rec.get('family')} — validate_publish.py found it unpublishable")
            continue
        if args.only and rec.get("family") != args.only:
            continue
        todo.append((task_id, rec))

    if not todo:
        print("nothing to upload")
        return 0

    failed = 0
    for task_id, rec in todo:
        repo = f"youttiao/{rec.get('repo')}"
        cmd = [str(PYTHON), str(SCRIPT), rec.get("run_dir"), "--repo", repo, "--no-private"]
        print(f"upload {rec.get('family')} -> https://huggingface.co/{repo}", flush=True)
        if args.dry_run:
            print("   " + " ".join(cmd))
            continue
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        out = (proc.stdout or "") + (proc.stderr or "")
        tail = [ln.strip() for ln in out.splitlines()
                if any(k in ln for k in ("uploaded", "https://huggingface.co", "error", "WARNING"))]
        if proc.returncode != 0:
            failed += 1
        print(f"   exit {proc.returncode}")
        for ln in tail[-4:]:
            print(f"   {ln}")

    print()
    print(f"{len(todo)} task(s) · {len(todo) - failed} uploaded · {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
