#!/usr/bin/env python3
"""Give every published night-queue policy its canonical preview, and upload it.

For each job in `share/night_state.json` whose status is `done`:

1. `publish_from_run.py <run dir> --repo <repo> --task <id> --render-preview --dry-run`
   renders the preview with the simulator in `repos/microduck-sim` (the duck under the
   daemon's own rules: the period the reader will configure, hand-back at phi = 0.7) and
   writes a staged repo folder with `media/preview.mp4`, `replay.mp4`, a regenerated
   `README.md` and a `manifest.json` that now carries `eval.render`.
2. The staged `policy.onnx` is compared with the one already on the Hub. It is **never
   uploaded**: the weights that are published stay exactly the bytes that are published.
3. Everything else in the staged folder is uploaded, so the site finds `media/preview.mp4`
   and can show the render report beside it.

    python D:\\duck\\share\\tools\\render_and_upload_previews.py --dry-run
    python D:\\duck\\share\\tools\\render_and_upload_previews.py
    python D:\\duck\\share\\tools\\render_and_upload_previews.py --only Expressive-Hmph
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

DUCK = Path("D:/duck")
STATE = DUCK / "share" / "night_state.json"
RL = DUCK / "repos" / "microduck_rl"
PYTHON = RL / ".venv" / "Scripts" / "python.exe"
PUBLISH = RL / "scripts" / "publish_from_run.py"
STAGED = RL  # --dry-run writes ./publish-<name>/ under the working directory


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strip_render(manifest: dict) -> dict:
    """The manifest without the block this run adds, for comparing with the Hub's."""
    copy = json.loads(json.dumps(manifest))
    block = copy.get("eval")
    if isinstance(block, dict):
        block.pop("render", None)
        if not block:
            copy.pop("eval", None)
    return copy


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="only this family")
    ap.add_argument("--dry-run", action="store_true", help="render, upload nothing")
    args = ap.parse_args(argv)

    jobs = json.loads(STATE.read_text(encoding="utf-8")).get("jobs", {})
    todo = [
        (task_id, rec)
        for task_id, rec in sorted(jobs.items())
        if rec.get("status") == "done" and (not args.only or rec.get("family") == args.only)
    ]
    if not todo:
        print("nothing to render")
        return 0

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    failures = 0
    for task_id, rec in todo:
        family = rec.get("family") or task_id
        repo = f"youttiao/{rec['repo']}"
        print(f"\n=== {family}  ->  {repo}", flush=True)

        cmd = [
            str(PYTHON), str(PUBLISH), rec["run_dir"],
            "--repo", repo, "--task", task_id,
            "--render-preview", "--dry-run",
        ]
        code = subprocess.run(cmd, cwd=str(RL)).returncode
        if code != 0:
            print(f"   FAILED to render (exit {code})", file=sys.stderr)
            failures += 1
            continue

        staged = STAGED / f"publish-{repo.rsplit('/', 1)[-1].removeprefix('microduck-')}"
        # `publish_from_run.py --dry-run` names the folder after the policy name, which is
        # the repo stem without the `microduck-` prefix; fall back to scanning for it.
        if not staged.is_dir():
            candidates = sorted(RL.glob("publish-*"), key=lambda p: p.stat().st_mtime, reverse=True)
            staged = candidates[0] if candidates else staged
        preview = staged / "media" / "preview.mp4"
        if not preview.is_file():
            print(f"   FAILED: no media/preview.mp4 in {staged}", file=sys.stderr)
            failures += 1
            continue

        # The weights: compare, never replace.
        published = Path(hf_hub_download(repo, "policy.onnx", repo_type="model"))
        same = sha256(published) == sha256(staged / "policy.onnx")
        print(f"   policy.onnx {'identical to the published one' if same else 'DIFFERS from the published one'}"
              f" (published bytes are kept either way)")

        staged_manifest = json.loads((staged / "manifest.json").read_text(encoding="utf-8"))
        hub_manifest = json.loads(
            Path(hf_hub_download(repo, "manifest.json", repo_type="model")).read_text(encoding="utf-8")
        )
        if strip_render(staged_manifest) != strip_render(hub_manifest):
            print("   WARNING: the manifest differs from the published one beyond eval.render")

        report = (staged_manifest.get("eval") or {}).get("render") or {}
        print(f"   render: fell_over={report.get('fell_over')} "
              f"completes_at_phi={report.get('motion_completes_at_phi')} "
              f"period_used={report.get('period_used_s')} trained={report.get('period_trained_s')} "
              f"frames={report.get('frames')}")

        if args.dry_run:
            print(f"   dry run: would upload {staged} (without policy.onnx)")
            continue

        commit = api.upload_folder(
            repo_id=repo,
            repo_type="model",
            folder_path=str(staged),
            ignore_patterns=["policy.onnx"],
            commit_message=f"canonical preview for {family} (simulator, daemon rules)",
        )
        print(f"   uploaded: {getattr(commit, 'commit_url', repo)}")

    print(f"\n{len(todo)} task(s) · {len(todo) - failures} done · {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
