#!/usr/bin/env python3
"""One command to see where the night stands.

Prints the flamingo v2 training progress, the two measurement instruments
point by point (v2 against v1), what is already published on the Hub and what
the website's 3D replays still miss. Read-only: it writes nothing and pushes
nothing.

    python D:\\duck\\share\\tools\\duck_status.py            # local files only
    python D:\\duck\\share\\tools\\duck_status.py --hub      # also asks the Hub
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import time
import urllib.error
import urllib.request

DUCK = pathlib.Path("D:/duck")
RL = DUCK / "repos" / "microduck_rl"
SHARE = DUCK / "share"
FLAMINGO_DIR = RL / "logs" / "rsl_rl" / "flamingocyclehard_flat_hd1910"
#: v1's own run directory. v2 is every other run of that family -- including
#: the ones a resumed attempt wrote, because a resumed run gets its own
#: directory and the numbers of that run are the ones that matter now.
#:
#: The floor matters: v1's directory holds a model_2800.pt of its own, and
#: picking that up would mean measuring v1's policy where v2's was asked for
#: -- a file name and a size that look exactly right.
V2_FLOOR = "2026-12-08_10-29-15"
GATE_LOG = SHARE / "flamingo_side_gate_history.jsonl"
LONG_V2 = SHARE / "flamingo_v2-ramp_trajectory_verdict.json"
LONG_V1 = SHARE / "flamingo_v1_trajectory_verdict.json"
PLAN = SHARE / "night_publish_plan.json"
REPLAY_DIR = pathlib.Path("D:/duck/repos/microduck-platform/app/static/replay")
TARGETS = pathlib.Path("D:/duck/repos/microduck-sim/tools/replay_targets.json")


def head(title: str) -> None:
    print(f"\n=== {title}")


def load_json(path: pathlib.Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def v2_runs() -> list[pathlib.Path]:
    """Every run directory of the flamingo family that belongs to v2.

    A resumed run writes into a new directory, so v2's checkpoints live in
    two of them: the 10:29 run holds it100..it1900 and the 13:08 restart
    holds it1900 onwards. Only runs from v2's first run onwards are counted,
    so v1's directory (which has a model_2800.pt of its own) is out.
    """
    if not FLAMINGO_DIR.is_dir():
        return []
    runs = [d for d in FLAMINGO_DIR.iterdir()
            if d.is_dir() and "_".join(d.name.split("_")[:2]) >= V2_FLOOR]
    return [d for d in runs if list(d.glob("model_*.pt"))]


def v2_run() -> pathlib.Path | None:
    """The run that is training now: the newest one that is not v1's."""
    runs = v2_runs()
    if not runs:
        return None
    runs.sort(key=lambda d: d.stat().st_mtime)
    return runs[-1]


def training_progress() -> None:
    head("flamingo v2 训练进度")
    run = v2_run()
    if run is None:
        print(f"  在 {FLAMINGO_DIR} 里找不到 v2 的运行目录")
        return
    ckpts = sorted(run.glob("model_*.pt"),
                   key=lambda p: int(re.search(r"model_(\d+)\.pt", p.name).group(1)))
    if not ckpts:
        print("  还没有 checkpoint")
        return
    newest = ckpts[-1]
    iteration = int(re.search(r"model_(\d+)\.pt", newest.name).group(1))
    age = time.time() - newest.stat().st_mtime
    print(f"  运行目录: {run.name}")
    print(f"  最新 checkpoint: {newest.name}  ({int(age)} 秒前写入)")
    print(f"  进度: {iteration}/4500")
    # The rate is read off the last two checkpoints, not assumed: the queue
    # shares the machine with the measurements, and the rate moves.
    if len(ckpts) >= 2:
        older = ckpts[-2]
        old_it = int(re.search(r"model_(\d+)\.pt", older.name).group(1))
        minutes = (newest.stat().st_mtime - older.stat().st_mtime) / 60.0
        if minutes > 0 and iteration > old_it:
            per_iter = minutes / (iteration - old_it)
            left = (4500 - iteration) * per_iter
            print(f"  速度: {per_iter * 100:.1f} 分钟/百轮  →  预计 "
                  f"{time.strftime('%H:%M', time.localtime(time.time() + left * 60))} 训完")
    if age < 900 and iteration < 4500:
        print(f"  （{int(age)} 秒前还在写，训练在跑）")
    running = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         "Where-Object { $_.CommandLine -like '*train.exe*' }).Count"],
        capture_output=True, text=True).stdout.strip()
    print(f"  训练进程数: {running or '?'}")


def gate_points() -> None:
    head("逐侧闸门（脚本化口径，绝对高度）")
    if not GATE_LOG.is_file():
        print("  没有历史文件")
        return
    rows = []
    v2 = {str(d) for d in v2_runs()}
    for line in GATE_LOG.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("run_dir") in v2:
            rows.append(row)
    print("  迭代    右/左 (mm)        相对 (mm)        通过")
    for row in rows:
        print(f"  {str(row.get('iteration')):>6s}  "
              f"{str(row.get('right_stance_mean_mm')):>7s} / {str(row.get('left_stance_mean_mm')):<7s}  "
              f"{str(row.get('right_rel_mean_mm')):>7s} / {str(row.get('left_rel_mean_mm')):<7s}  "
              f"{'✓' if row.get('passed') else '✗'}")


def long_points() -> None:
    head("随机命令口径（长采样）v2 vs v1")
    v2 = load_json(LONG_V2, {})
    v1 = load_json(LONG_V1, {})
    print("  迭代   v2 单脚%  两脚在地%  摔倒/1000   v1 单脚%  v1 右/左 (mm)")
    for key in sorted(set(v2) | set(v1), key=lambda k: int(k)):
        a = v2.get(key) or {}
        b = v1.get(key) or {}
        sides = b.get("per_side") or {}
        def mm(name: str) -> str:
            row = sides.get(name) or {}
            value = row.get("mean_swing_clearance_mm")
            return "—" if value is None else f"{value}"
        print(f"  {key:>6s}   {str(a.get('correct_single_support_pct')):>6s}   "
              f"{str(a.get('both_down_while_asked_pct')):>7s}   "
              f"{str(a.get('fall_rate_per_1000_steps')):>6s}    "
              f"{str(b.get('correct_single_support_pct')):>6s}   "
              f"{mm('right_stance')} / {mm('left_stance')}")


def published(hub: bool) -> None:
    head("今晚训完、Hub 上的策略")
    rows = load_json(PLAN, [])
    done = [r for r in rows if str(r.get("status")) == "done"
            and "-hd1910" in (r.get("hd1910_repo") or "")]
    for row in done:
        repo = row.get("hd1910_repo")
        note = ""
        if hub:
            note = hub_state(repo)
        print(f"  {row.get('family'):<34s} {repo}  {note}")
    if hub:
        head("站点 3D 回放")
        targets = load_json(TARGETS, [])
        have = set()
        for path in REPLAY_DIR.glob("*.json"):
            if path.name == "index.json" or path.name.startswith("scene-"):
                continue
            doc = load_json(path, {})
            if doc.get("slug"):
                have.add(doc["slug"])
        missing = [t["slug"] for t in targets if t["slug"] not in have]
        print(f"  目标 {len(targets)} 条 · 已有回放 {len(have)} 条")
        for slug in missing:
            print(f"  还缺: {slug}")


def hub_state(repo: str) -> str:
    """What the Hub serves for this repository right now."""
    repo_id = repo if "/" in repo else f"youttiao/{repo}"
    url = f"https://huggingface.co/api/models/{repo_id}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return "（Hub 上不存在）" if exc.code == 404 else f"（HTTP {exc.code}）"
    except Exception as exc:  # noqa: BLE001
        return f"（{exc}）"
    files = [f.get("rfilename", "") for f in data.get("siblings", [])]
    has = "policy.onnx" in files
    modified = str(data.get("lastModified", ""))[:16]
    return f"有 policy.onnx · {modified}" if has else "无 policy.onnx"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hub", action="store_true", help="also ask the Hub what is published")
    args = parser.parse_args()

    print(f"MicroDuck 夜间状态 · {time.strftime('%Y-%m-%d %H:%M:%S')}")
    training_progress()
    gate_points()
    long_points()
    published(args.hub)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
