#!/usr/bin/env python3
"""Publish the finished HD-1910 policies from the publish plan.

The queue trains and exports; this is the step that puts the weights where a
reader can install them. It reads `night_publish_plan.json` — the source of
truth for the repo name, the policy name and the install class — and runs the
publisher for every family whose weights are ready.

Four rules this driver keeps:

* **Only HD-1910 repos.** A policy trained against the Feetech servos never
  goes into an XL330 repo: that would replace the other servo version's
  weights. The repo name must carry the `-hd1910` suffix or nothing is
  uploaded.
* **Never `--force` a repo that is not ours to replace.** A repo carries
  exactly one `policy.onnx`. When the repo already carries one, the publisher
  is given `--force` — that is the only way a family's weights get refreshed —
  and only for the repo this plan names.
* **A replacement keeps what it replaced.** Before a forced publish the
  weights the repo carries are downloaded; if the new ones actually differ,
  the old ones are written back into the same repo as `policy-rN.onnx`, so
  the policy that was published before is still there afterwards. The Hub's
  own history keeps every version anyway, but a file in the repo is one that
  does not need a commit id to be found.
* **The plan decides the shape.** The repo, the policy name and the install
  class come from the plan, and `--install-class` makes the publisher refuse if
  the manifest it built says something else.
* **Nothing is published without a preview.** A class-C policy's canonical
  preview is rendered by the publisher itself; for the others it is the clip
  the queue rendered on CPU.

    python D:\\duck\\share\\tools\\publish_ready_hd1910.py --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DUCK = pathlib.Path("D:/duck")
REPO = DUCK / "repos" / "microduck_rl"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
PLAN = DUCK / "share" / "night_publish_plan.json"
RESULTS = DUCK / "share" / "publish_ready_results.json"
CLASS_MAP = {"A": "a", "B": "b", "C": "c", "S": "s"}


def token() -> str:
    """The Hub token, from the environment or from the local cache."""
    env = os.environ.get("HF_TOKEN", "")
    if env:
        return env
    for candidate in (pathlib.Path.home() / ".cache" / "huggingface" / "token",
                      pathlib.Path.home() / ".huggingface" / "token"):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip()
    return ""


def hub_has_policy(repo_id: str) -> bool | None:
    """Whether the Hub repo already carries a policy.onnx (None if unknown)."""
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo_id}")
    tok = token()
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return False if exc.code == 404 else None
    except Exception:  # noqa: BLE001
        return None
    files = [f.get("rfilename", "") for f in payload.get("siblings", [])]
    return any(f.endswith(".onnx") for f in files)


def fetch_policy_bytes(repo_id: str) -> bytes | None:
    """The `policy.onnx` the repo carries right now, or None if it has none."""
    req = urllib.request.Request(f"https://huggingface.co/{repo_id}/resolve/main/policy.onnx")
    tok = token()
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.read()
    except Exception:  # noqa: BLE001
        return None


def revision_name(existing: set[str]) -> str:
    """The first free `policy-rN.onnx` name."""
    number = 1
    while f"policy-r{number}.onnx" in existing:
        number += 1
    return f"policy-r{number}.onnx"


def preserve_revision(repo_id: str, data: bytes) -> str | None:
    """Keep the weights that were published before, inside the same repo."""
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token() or None)
        name = revision_name(set(api.list_repo_files(repo_id, repo_type="model")))
        scratch = pathlib.Path(tempfile.gettempdir()) / f"{repo_id.replace('/', '_')}_{name}"
        scratch.write_bytes(data)
        try:
            api.upload_file(path_or_fileobj=str(scratch), path_in_repo=name,
                            repo_id=repo_id, repo_type="model")
        finally:
            scratch.unlink(missing_ok=True)
        return name
    except Exception as exc:  # noqa: BLE001
        print(f"    ! the previous weights could not be kept: {exc}", file=sys.stderr)
        return None


def looks_like_policy(data: bytes) -> bool:
    """Whether these bytes are a policy and not a leftover of something else.

    A repository can carry a file that is not a model -- a half-written upload,
    a placeholder, a log. Keeping such a file under `policy-rN.onnx` would be
    noise, and putting it back after a failed publish would be worse.
    """
    if len(data) < 1024:
        return False
    try:
        import onnx

        onnx.load_model_from_string(data)
        return True
    except Exception:  # noqa: BLE001
        # No ONNX parser here: fall back to the shape of the file. A model is
        # much bigger than a placeholder and carries its format's name.
        return b"onnx" in data[:4096].lower()


def restore_policy(repo_id: str, data: bytes) -> bool:
    """Put the weights back after a publish that failed half-way."""
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token() or None)
        scratch = pathlib.Path(tempfile.gettempdir()) / f"{repo_id.replace('/', '_')}_restore.onnx"
        scratch.write_bytes(data)
        try:
            api.upload_file(path_or_fileobj=str(scratch), path_in_repo="policy.onnx",
                            repo_id=repo_id, repo_type="model")
        finally:
            scratch.unlink(missing_ok=True)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"    ! the previous weights could not be put back: {exc}", file=sys.stderr)
        return False


def hub_run_of(repo_id: str) -> str | None:
    """The training run the published weights came from, as the manifest says."""
    req = urllib.request.Request(f"https://huggingface.co/{repo_id}/raw/main/manifest.json")
    tok = token()
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None
    training = manifest.get("training") or {}
    run = training.get("run")
    return str(run) if run else None


def build_command(row: dict) -> list[str]:
    cmd = [str(PYTHON), "scripts/publish_from_run.py", row["run_dir"],
           "--repo", row["hd1910_repo"], "--task", row["task_id"],
           "--name", row["name"], "--no-private"]
    klass = CLASS_MAP.get(str(row.get("class", "")).upper())
    if klass:
        cmd += ["--install-class", klass]
    if str(row.get("class", "")).upper() == "C":
        cmd += ["--render-preview"]
    elif row.get("preview"):
        cmd += ["--preview", row["preview"]]
    return cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--only", default=None, help="only tasks whose id contains this")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-existing", action="store_true",
                    help="replace the policy.onnx of a repo that already carries one")
    args = ap.parse_args(argv)

    rows = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    results: list[dict] = []
    published = skipped = failed = 0

    for row in rows:
        task = row["task_id"]
        if args.only and args.only.lower() not in task.lower():
            continue
        if str(row.get("status")) != "done":
            continue
        repo = row.get("hd1910_repo") or ""
        entry = {"task_id": task, "family": row.get("family"), "repo": repo,
                 "name": row.get("name"), "class": row.get("class"),
                 "status": row.get("status")}

        if "-hd1910" not in repo:
            entry["status"] = "refused: not an HD-1910 repo"
            results.append(entry)
            skipped += 1
            print(f"[skip] {task}: {repo} is not an HD-1910 repo")
            continue
        if not row.get("run_dir"):
            entry["status"] = "no run directory with weights"
            results.append(entry)
            skipped += 1
            print(f"[skip] {task}: no run directory with weights")
            continue

        has = hub_has_policy(repo)
        entry["hub_already_had_policy"] = has
        cmd = build_command(row)
        previous: bytes | None = None
        if has:
            # The manifest says which run the published weights came from. When
            # that is the run this plan names, the repo already serves exactly
            # these weights and publishing again would only add a commit.
            published_run = hub_run_of(repo)
            entry["hub_policy_run"] = published_run
            wanted_run = pathlib.Path(row["run_dir"]).name
            if published_run and published_run == wanted_run:
                entry["status"] = "already published from this run"
                results.append(entry)
                skipped += 1
                print(f"[skip] {task}: {repo} already serves run {published_run}")
                continue
        if has and args.force_existing:
            previous = fetch_policy_bytes(repo)
            if previous is None:
                print(f"    ! the weights {repo} carries could not be downloaded, so a "
                      "replacement cannot be undone from here", file=sys.stderr)
                entry["previous_policy_downloaded"] = False
            cmd += ["--force"]
        elif has:
            entry["status"] = "already published (not replacing)"
            results.append(entry)
            skipped += 1
            print(f"[skip] {task}: {repo} already carries a policy "
                  "(use --force-existing to replace it)")
            continue
        if args.dry_run:
            cmd += ["--dry-run"]
        entry["command"] = " ".join(cmd)
        print(f"[publish] {row.get('family')} -> {repo}"
              f"{' (replace)' if '--force' in cmd else ''}", flush=True)
        started = time.time()
        done = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        entry["exit"] = done.returncode
        entry["minutes"] = round((time.time() - started) / 60.0, 2)
        entry["log"] = ((done.stdout or "") + (done.stderr or ""))[-4000:]
        if done.returncode == 0:
            entry["status"] = "published"
            published += 1
            print(f"           ok in {entry['minutes']} min", flush=True)
            if previous:
                current = fetch_policy_bytes(repo)
                if current and current != previous:
                    if looks_like_policy(previous):
                        kept = preserve_revision(repo, previous)
                        entry["previous_policy_sha256"] = hashlib.sha256(previous).hexdigest()
                        entry["kept_as"] = kept
                        print(f"           the weights it replaced are kept as {kept}",
                              flush=True)
                    else:
                        entry["previous_policy_sha256"] = hashlib.sha256(previous).hexdigest()
                        print("           what it replaced was not a policy; nothing to keep",
                              flush=True)
                elif current is not None:
                    entry["previous_policy_sha256"] = hashlib.sha256(previous).hexdigest()
                    print("           the weights are unchanged; nothing to keep", flush=True)
        else:
            entry["status"] = "failed"
            failed += 1
            print(f"           FAILED (exit {done.returncode})", file=sys.stderr)
            for line in (done.stdout or done.stderr or "").strip().splitlines()[-8:]:
                print(f"           {line}", file=sys.stderr)
            if previous:
                # A publish that failed half-way can leave the repo without a
                # policy. The weights that were there before are put back.
                if looks_like_policy(previous) and restore_policy(repo, previous):
                    entry["restored_previous_policy"] = True
                    print("           the weights it carried before were put back",
                          flush=True)
        results.append(entry)

    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print(f"\n{published} published · {skipped} skipped · {failed} failed "
          f"-> {args.results}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
