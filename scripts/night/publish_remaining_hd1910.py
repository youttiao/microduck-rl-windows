#!/usr/bin/env python3
"""Publish the two HD-1910 families that are still training tonight.

The queue owns the GPU; this script only waits, renders on CPU and publishes.

    python D:\\duck\\runs\\publish_remaining_hd1910.py

It waits for the queue to record both jobs as `done`, rebuilds the publish plan
from the queue state, renders the canonical preview for the class-A family (the
publisher cannot render one itself), publishes both families and writes
`D:\\duck\\runs\\publish_remaining_hd1910.json` with what happened.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

DUCK = Path("D:/duck")
RLA = DUCK / "repos" / "microduck_rl"
SIMPY = DUCK / "repos" / "microduck-sim" / ".venv" / "Scripts" / "python.exe"
ONNXDIR = DUCK / "logs" / "night" / "onnx"
VIDEO = DUCK / "logs" / "night" / "video"
STATE = DUCK / "share" / "night_state_hd1910.json"
PLAN = DUCK / "share" / "night_publish_plan.json"
RESULTS = DUCK / "runs" / "publish_remaining_hd1910.json"

#: (task id, install class, the substring the publisher filters on)
#:
#: RollerStandUp is NOT in this list on purpose: `microduck_roller_standup_env_cfg`
#: derives from the rollers env, so it trains the WHEELED duck (standing on
#: wheels), not the footed one the user has. That is a different body -- it needs
#: newly printed parts -- and the user asked for the official parts only. Its
#: weights stay on disk; it is published only if the user asks for that chassis.
TARGETS = [
    ("Mjlab-Expressive-Cmu01T01PlaygroundJump-MicroDuck-HD1910", "C", "PlaygroundJump"),
]

#: trained tonight but deliberately not published (see TARGETS)
KEEP_LOCAL = ["Mjlab-RollerStandUp-Flat-MicroDuck-HD1910"]

#: how long to wait for the queue (the deadline is 09:00)
WAIT_SECONDS = float(os.environ.get("WAIT_SECONDS", "9000"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path, timeout: float) -> int:
    log("run: " + " ".join(str(c) for c in cmd))
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""  # the queue owns the VRAM
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), timeout=timeout, env=env,
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT after {timeout}s")
        return 124
    out = (proc.stdout or "") + (proc.stderr or "")
    for line in out.splitlines()[-12:]:
        log("   | " + line)
    return proc.returncode


def state_status(task_id: str) -> str | None:
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rec = (state.get("jobs") or {}).get(task_id) or {}
    return rec.get("status")


def wait_for(task_id: str, deadline: float) -> bool:
    """Wait until the queue says the job is done and the ONNX is on disk."""
    onnx = ONNXDIR / f"{task_id}.onnx"
    while time.time() < deadline:
        status = state_status(task_id)
        if status == "done" and onnx.is_file() and onnx.stat().st_size > 0:
            time.sleep(15)  # let the writer close the file
            return True
        if status in ("failed_train", "failed_smoke", "failed_export"):
            log(f"{task_id}: the queue recorded {status}")
            return False
        log(f"{task_id}: still {status or 'unknown'} "
            f"({int(deadline - time.time()) // 60} min left)")
        time.sleep(60)
    return False


def render_preview(task_id: str, onnx: Path, seconds: float) -> Path | None:
    out = VIDEO / f"{task_id}.mp4"
    VIDEO.mkdir(parents=True, exist_ok=True)
    if out.is_file() and out.stat().st_size > 0 and out.stat().st_mtime >= onnx.stat().st_mtime:
        log(f"{task_id}: the clip is already there")
        return out
    cmd = [str(SIMPY), str(RLA / "scripts" / "render_any.py"), task_id, str(onnx),
           str(out), "--device", "cpu", "--render-every", "2", "--seconds", str(seconds)]
    code = run(cmd, RLA, timeout=1800)
    if code != 0 or not out.is_file() or out.stat().st_size == 0:
        log(f"{task_id}: the preview render failed (exit {code})")
        return None
    log(f"{task_id}: preview {out.stat().st_size // 1024} KB")
    return out


def main() -> int:
    deadline = time.time() + WAIT_SECONDS
    results: list[dict] = []

    ready: list[tuple[str, str, str]] = []
    for task_id, klass, filt in TARGETS:
        if wait_for(task_id, deadline):
            ready.append((task_id, klass, filt))
        else:
            results.append({"task_id": task_id, "class": klass, "status": "not ready"})

    if not ready:
        log("nothing to publish")
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return 1

    # The plan carries the run directory, the ONNX and the class; it has to be
    # rebuilt from the queue state now that the jobs are done.
    code = run([str(SIMPY), str(DUCK / "share" / "tools" / "night_publish_plan.py"),
                "--json", str(PLAN)], DUCK, timeout=900)
    log(f"plan rebuilt (exit {code})")

    for task_id, klass, filt in ready:
        onnx = ONNXDIR / f"{task_id}.onnx"
        if klass != "C":
            # A class-A family is a one-shot skill: the publisher does not render
            # a clip for it, so the canonical preview has to exist first.
            clip = render_preview(task_id, onnx, seconds=6.0)
            if clip is None:
                results.append({"task_id": task_id, "class": klass,
                                "status": "no preview clip"})
                continue
        code = run([str(SIMPY), str(DUCK / "runs" / "publish_night_hd1910.py"),
                    "--only", filt], DUCK, timeout=3600)
        results.append({"task_id": task_id, "class": klass,
                        "status": "published" if code == 0 else f"publish exit {code}"})
        log(f"{task_id}: publish exit {code}")

    for task_id in KEEP_LOCAL:
        onnx = ONNXDIR / f"{task_id}.onnx"
        if wait_for(task_id, deadline):
            results.append({"task_id": task_id, "status": "trained, kept local",
                            "why": "the wheeled chassis -- a different body, it needs "
                                   "newly printed parts, so it is not published"})
        else:
            results.append({"task_id": task_id, "status": "not ready"})

    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
