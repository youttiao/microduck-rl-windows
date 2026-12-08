#!/usr/bin/env python3
"""Add the canonical preview (`media/preview.mp4`) to the finished night-queue policies.

The preview is rendered by the simulator in `microduck-sim` (`--render-preview`): the duck under
the daemon's own rules, driven at the period the robot will be configured with and handed back at
70% of the cycle. A training-time replay is never substituted for it.

    python publish_previews.py             # dry-run all of them and print each render's verdict
    python publish_previews.py --publish   # upload (needs --force: the repos already carry policy.onnx)

Every run's verdict is printed BEFORE anything is uploaded, so a preview that shows the duck
falling or a truncated move can be stopped instead of published.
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

DRY_RUN_LINE = re.compile(r"\[publish\] dry run: wrote (\S+?)/")
UPLOAD_LINE = re.compile(r"\[publish\] uploaded: (\S+)")


def verdict(manifest_path: Path) -> str:
    """One line per render: the facts that decide whether the clip may be published."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report, do not crash the batch
        return f"MANIFEST UNREADABLE ({exc})"
    render = (manifest.get("eval") or {}).get("render")
    if not render:
        return "NO RENDER REPORT in the manifest"
    flags = []
    if render.get("fell_over"):
        flags.append(f"FELL at frame {render.get('fell_at_frame')}")
    if render.get("truncated"):
        flags.append("TRUNCATED")
    used, trained = render.get("period_used_s"), render.get("period_trained_s")
    if used is not None and trained is not None and abs(used - trained) > 1e-6:
        flags.append(f"PERIOD MISMATCH used={used} trained={trained}")
    if not render.get("handed_back"):
        flags.append("NOT HANDED BACK")
    state = "clean" if not flags else " | ".join(flags)
    return (f"{state} | period {used}s (trained {trained}s) | motion ends phi "
            f"{render.get('motion_completes_at_phi')} | handed back phi "
            f"{render.get('handed_back_at_phi')} | {render.get('frames')} frames @ "
            f"{render.get('fps')} fps | fell_over={render.get('fell_over')} | "
            f"min_up_z={render.get('min_up_z')} | renderer {render.get('renderer_commit')}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--publish", action="store_true", help="upload; default is a dry run")
    ap.add_argument("--only", default=None, help="only this family")
    args = ap.parse_args(argv)

    jobs = json.loads(STATE.read_text(encoding="utf-8"))["jobs"]
    todo = [(t, r) for t, r in sorted(jobs.items()) if r.get("status") == "done"]
    if args.only:
        todo = [(t, r) for t, r in todo if r.get("family") == args.only]
    if not todo:
        print("nothing to do")
        return 0

    print(f"{len(todo)} run(s) · mode: {'UPLOAD' if args.publish else 'dry run'}\n")
    failed = 0
    for task_id, rec in todo:
        repo = f"youttiao/{rec['repo']}"
        cmd = [str(PYTHON), str(SCRIPT), str(rec["run_dir"]), "--repo", repo,
               "--task", task_id, "--render-preview", "--no-private", "--force"]
        if not args.publish:
            cmd.append("--dry-run")
        proc = subprocess.run(cmd, cwd=str(DUCK), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        out = (proc.stdout or "") + (proc.stderr or "")
        print(f"{rec.get('family')}  ({task_id})")
        print(f"   exit {proc.returncode}")
        if proc.returncode != 0:
            failed += 1
            for line in out.splitlines()[-6:]:
                print(f"   {line.rstrip()}")
            continue
        if args.publish:
            url = UPLOAD_LINE.search(out)
            print(f"   {url.group(1) if url else 'uploaded (no url captured)'}")
            for line in out.splitlines():
                if "manifest gate" in line or "scripted phase motion" in line or "the move lasts" in line:
                    print(f"   {line.rstrip()}")
        else:
            match = DRY_RUN_LINE.search(out)
            if not match:
                print("   could not find the dry-run directory in the output")
                continue
            staged = Path(match.group(1))
            print(f"   {verdict(staged / 'manifest.json')}")
            clip = staged / "media" / "preview.mp4"
            print(f"   media/preview.mp4: {clip.stat().st_size if clip.is_file() else 0} bytes")

    print(f"\n{len(todo)} run(s) · {len(todo) - failed} ok · {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
