#!/usr/bin/env python3
"""Check a published policy's manifest against the contract it has to honour.

Publishing is the last step, and the file on the Hub is the only thing that
matters there: a manifest with a wrong install class or a missing servo field
still installs, and still looks fine in a file listing.  So it is read back
off the Hub and checked against the same numbers the training run and the
publish plan used.

    python check_published_manifest.py youttiao/microduck-expressive-cmu43t01walk-hd1910
    python check_published_manifest.py --all
"""
from __future__ import annotations

import argparse
import json
import urllib.request

HUB = "https://huggingface.co/{repo}/raw/main/manifest.json"
API = "https://huggingface.co/api/models?author=youttiao&limit=200"

#: The contract every MicroDuck policy has to honour.
OBS_LEN = 61
ACTION_LEN = 14
CONTROL_HZ = 50


def get_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "microduck-night"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check(repo: str) -> list[str]:
    problems: list[str] = []
    manifest = get_json(HUB.format(repo=repo))
    robot = manifest.get("robot") or {}

    def want(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    want(manifest.get("obs_len") == OBS_LEN, f"obs_len={manifest.get('obs_len')} (应为 {OBS_LEN})")
    want(manifest.get("action_len") == ACTION_LEN,
         f"action_len={manifest.get('action_len')} (应为 {ACTION_LEN})")
    want(robot.get("control_hz") == CONTROL_HZ,
         f"control_hz={robot.get('control_hz')} (应为 {CONTROL_HZ})")
    want(bool(robot.get("servos")), "robot.servos 没写")
    want(bool(manifest.get("name")), "name 没写")
    want(bool((manifest.get("training") or {}).get("task_id")), "training.task_id 没写")
    want(bool((manifest.get("eval") or {}).get("install_class")),
         "eval.install_class 没写")
    want(bool(manifest.get("command")), "command 块没写")
    want(manifest.get("schema_version") is not None, "schema_version 没写")

    files = get_json(f"https://huggingface.co/api/models/{repo}")
    names = [f.get("rfilename", "") for f in files.get("siblings", [])]
    want(any(n.endswith(".onnx") for n in names), "仓库里没有 policy.onnx")
    want("README.md" in names, "仓库里没有 README.md")

    print(f"\n=== {repo} ===")
    print(f"  name          {manifest.get('name')}")
    print(f"  robot.servos  {robot.get('servos')}   obs {manifest.get('obs_len')} "
          f"action {manifest.get('action_len')} hz {robot.get('control_hz')}")
    print(f"  task_id       {(manifest.get('training') or {}).get('task_id')}")
    print(f"  install_class {(manifest.get('eval') or {}).get('install_class')}")
    print(f"  kind          {manifest.get('kind')}   duration_s {manifest.get('duration_s')}")
    print(f"  files         {', '.join(sorted(names))}")
    if problems:
        for problem in problems:
            print(f"  ✘ {problem}")
    else:
        print("  ✔ 合约字段齐全")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repos", nargs="*")
    ap.add_argument("--all", action="store_true", help="check every repo of the account")
    args = ap.parse_args()

    repos = list(args.repos)
    if args.all or not repos:
        repos = [r.get("id") for r in get_json(API) if r.get("id")]

    bad = 0
    for repo in repos:
        bad += len(check(repo))
    print(f"\n{len(repos)} 个仓库，{bad} 个问题")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
