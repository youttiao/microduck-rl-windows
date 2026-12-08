#!/usr/bin/env python3
"""Read the manifests of the published XL330 policies off the Hub and print the
fields that decide how the HD-1910 twins have to be shaped: the policy NAME,
the training TASK ID, the install class, the kind, the slot and the servo.

The names are not always the repo stem (the flamingo's repo is
`microduck-flamingo-cycle` but the policy inside it is called
`flamingo-cycle-hard`), and the site's family linking strips the servo suffix
off the name and the task id -- so both are worth knowing before publishing the
twins.

    python hub_names.py youttiao/microduck-flamingo-cycle ...
    python hub_names.py --from-plan D:\\duck\\share\\night_publish_plan.json
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

TOKEN = os.environ.get("HF_TOKEN", "")
if not TOKEN:
    # `huggingface_hub` keeps the login token here; the private repos need it.
    for candidate in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ):
        if candidate.is_file():
            TOKEN = candidate.read_text(encoding="utf-8").strip()
            break
API = "https://huggingface.co"


def fetch(repo_id: str) -> dict | None:
    url = f"{API}/{repo_id}/resolve/main/manifest.json"
    req = urllib.request.Request(url)
    if TOKEN:
        req.add_header("Authorization", f"Bearer {TOKEN}")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - a 401/404 is an answer too
        return {"__error__": str(exc)}


def row(repo_id: str) -> dict:
    m = fetch(repo_id)
    if m is None or "__error__" in m:
        return {"repo": repo_id, "error": (m or {}).get("__error__", "no manifest")}
    training = m.get("training") or {}
    return {
        "repo": repo_id,
        "name": m.get("name"),
        "task_id": training.get("task_id"),
        "kind": m.get("kind"),
        "slot": m.get("slot"),
        "encoding": (m.get("command") or {}).get("encoding"),
        "install_class": (m.get("eval") or {}).get("install_class"),
        "servos": (m.get("robot") or {}).get("servos"),
    }


def main(argv: list[str]) -> int:
    repos: list[str] = []
    for arg in argv:
        if arg.startswith("--from-plan="):
            plan = json.loads(Path(arg.split("=", 1)[1]).read_text(encoding="utf-8"))
            for entry in plan:
                repo = entry.get("xl330_repo")
                if repo:
                    repos.append(repo if "/" in repo else f"youttiao/{repo}")
        elif arg.startswith("--from-handover="):
            rows = json.loads(Path(arg.split("=", 1)[1]).read_text(encoding="utf-8"))
            for entry in rows:
                repo = (entry.get("repo") or "").replace("-hd1910", "")
                if repo:
                    repos.append(repo)
        else:
            repos.append(arg)
    seen: set[str] = set()
    for repo in repos:
        if repo in seen:
            continue
        seen.add(repo)
        data = row(repo)
        print(json.dumps(data, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
