"""Publish what the night has trained, record its 3D replays, and deploy the site.

The night trains in batches of families; this is the other half of that loop:
whatever finished training is put on the Hub, the website's 3D replay is
recorded for it, and the website's repository is pushed so the change is live.

It runs on a schedule, so it has to be safe to run again at any moment:

* **One at a time.** A lock file keeps two runs from publishing the same
  family at the same time.
* **Only our own HD-1910 policies.** The publisher refuses any repository that
  does not carry the `-hd1910` suffix, and this script additionally leaves the
  flamingo alone: the other session owns that family and publishes it itself.
* **Nothing is published twice.** The publisher asks the repo's manifest which
  training run produced the weights it serves, and skips the family when that
  is already the run this plan names.
* **A replacement keeps what it replaced.** The publisher writes the previous
  weights into the same repo as `policy-rN.onnx` before they are replaced, so
  the policy that was published before is still there afterwards.
* **The site is pushed last, and only what belongs to the replays.** The
  website's `main` is the deployment, so the commit is made with a message
  that says what changed, and the push is retried once against a fresh
  upstream.

    python D:\\duck\\setup\\run_night_publish.py
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

DUCK = pathlib.Path("D:/duck")
RL = DUCK / "repos" / "microduck_rl"
SIM = DUCK / "repos" / "microduck-sim"
PLATFORM = DUCK / "repos" / "microduck-platform"
RL_PYTHON = RL / ".venv" / "Scripts" / "python.exe"
SIM_PYTHON = SIM / ".venv" / "Scripts" / "python.exe"
PLAN = DUCK / "share" / "night_publish_plan.json"
WORK_PLAN = DUCK / "share" / "tmp" / "night_publish_plan_work.json"
DRIVER = DUCK / "share" / "tools" / "publish_ready_hd1910.py"
REFRESH_PLAN = DUCK / "setup" / "refresh_publish_plan.py"
RESULTS = DUCK / "share" / "publish_ready_results.json"
LOG = DUCK / "logs" / "night" / "night_publish.log"
LOCK = DUCK / "share" / "tmp" / "night_publish.lock"
SITE = "https://microduck.20231114.xyz"

#: Repositories this script does not touch: the other session publishes the
#: flamingo (v1 and v2), and a versioned repository is somebody else's job.
EXCLUDE_REPO_PARTS = ("flamingo", "-v2")


def log(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")


def run(argv: list[str], cwd: pathlib.Path | None = None, timeout: int = 3600) -> int:
    log("$ " + " ".join(str(a) for a in argv))
    done = subprocess.run([str(a) for a in argv], cwd=str(cwd) if cwd else None,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)
    tail = ((done.stdout or "") + (done.stderr or ""))[-2500:]
    if tail.strip():
        log(tail.strip())
    return done.returncode


def take_lock() -> bool:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if LOCK.is_file():
        try:
            pid = int(LOCK.read_text(encoding="utf-8").strip().splitlines()[0])
        except (OSError, ValueError):
            pid = 0
        if pid:
            try:
                import psutil  # noqa: PLC0415
                if psutil.pid_exists(pid):
                    log(f"another run is already going (pid {pid})")
                    return False
            except Exception:  # noqa: BLE001
                pass
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    return True


def work_plan() -> pathlib.Path | None:
    """The plan without the families this script does not publish."""
    if not PLAN.is_file():
        log(f"no plan at {PLAN}")
        return None
    rows = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    kept = [row for row in rows
            if not any(part in (row.get("hd1910_repo") or "") for part in EXCLUDE_REPO_PARTS)]
    WORK_PLAN.parent.mkdir(parents=True, exist_ok=True)
    WORK_PLAN.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"plan: {len(rows)} rows, {len(kept)} for this script")
    return WORK_PLAN


def publish(plan: pathlib.Path) -> int:
    return run([RL_PYTHON, DRIVER, "--plan", plan, "--results", RESULTS,
                "--force-existing"], cwd=RL, timeout=5400)


def replays() -> int:
    return run([SIM_PYTHON, SIM / "tools" / "publish_replays.py", "--from-site", SITE],
               cwd=SIM, timeout=5400)


def deploy_site() -> int:
    """Commit the replays and push them; the site's `main` is the deployment."""
    changed = subprocess.run(["git", "-C", str(PLATFORM), "status", "--porcelain"],
                             capture_output=True, text=True).stdout.strip()
    if not changed:
        log("nothing changed in the website's repository")
        return 0
    for line in changed.splitlines():
        log("  " + line)
    if any(not line[3:].startswith("app/static/replay") for line in changed.splitlines()):
        log("the website's repository has changes outside the replays; leaving them alone")
        return 0

    run(["git", "-C", PLATFORM, "add", "app/static/replay"], timeout=300)
    stat = subprocess.run(["git", "-C", str(PLATFORM), "diff", "--cached", "--stat"],
                          capture_output=True, text=True).stdout.strip()
    message = "三维回放：夜间训练发布的策略补上回放\n\n" + stat.replace("\n", "\n  ").strip()
    run(["git", "-C", PLATFORM, "commit", "-m", message], timeout=300)

    for attempt in (1, 2):
        run(["git", "-C", PLATFORM, "pull", "--rebase"], timeout=600)
        code = run(["git", "-C", PLATFORM, "push", "origin", "main"], timeout=600)
        if code == 0:
            head = subprocess.run(["git", "-C", str(PLATFORM), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
            log(f"deployed the site: {head}")
            return 0
        log(f"push attempt {attempt} failed; trying again against a fresh upstream")
    return 1


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    token = pathlib.Path(os.path.expanduser(r"~\.cache\huggingface\token"))
    if token.is_file():
        os.environ["HF_TOKEN"] = token.read_text(encoding="utf-8").strip()
    if not take_lock():
        return 0
    try:
        log("=== night publish start")
        run([RL_PYTHON, REFRESH_PLAN], timeout=900)
        plan = work_plan()
        if plan is None:
            return 1
        publish(plan)
        replays()
        deploy_site()
        log("=== night publish done")
        return 0
    finally:
        try:
            LOCK.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
