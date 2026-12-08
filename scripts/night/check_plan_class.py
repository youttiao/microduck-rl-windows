#!/usr/bin/env python3
"""Cross-check the publish plan against what the publisher will actually do.

The plan carries an install class per family (A/B/C/S, from the checklist). The
publisher derives its own class from the task's env config. If the two disagree,
the manifest would say something the plan did not mean — so every family is
classified here, with CUDA hidden so the night queue's two training jobs keep
their VRAM.

    python check_plan_class.py D:\\duck\\share\\night_publish_plan.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(r"D:\duck\repos\microduck_rl\scripts\publish_from_run.py")


def load_pfr():
    spec = importlib.util.spec_from_file_location("publish_from_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["publish_from_run"] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str]) -> int:
    plan_path = Path(argv[0] if argv else r"D:\duck\share\night_publish_plan.json")
    rows = json.loads(plan_path.read_text(encoding="utf-8"))
    pfr = load_pfr()
    mapping = {"A": "a", "B": "b", "C": "c", "S": "s"}
    bad = []
    for row in rows:
        task = row["task_id"]
        wanted = mapping.get(str(row.get("class", "")).upper())
        try:
            got, facts = pfr.classify_task(task)
        except Exception as exc:  # noqa: BLE001 - a task we cannot load is an answer too
            print(f"{task}: ERROR {exc}")
            bad.append((task, row.get("class"), "error"))
            continue
        flag = "ok " if got == wanted else "DIFF"
        extra = ""
        if got != wanted:
            bad.append((task, row.get("class"), got))
            extra = "   <-- the plan and the publisher disagree"
        print(f"{flag} {task:<58} plan={row.get('class')} publisher={got} "
              f"facts={ {k: v for k, v in facts.items() if k != 'episode_length_s'} }{extra}")
    print()
    if bad:
        print(f"{len(bad)} famil{'y' if len(bad) == 1 else 'ies'} disagree:")
        for task, wanted, got in bad:
            print(f"  {task}: plan {wanted} vs publisher {got}")
        return 1
    print(f"all {len(rows)} families agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
