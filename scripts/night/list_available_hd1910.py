#!/usr/bin/env python3
"""Which HD-1910 families could be trained, but are not in tonight's queue?

`list_unqueued_tasks.py` buckets by the XL330 task name, so a family that IS
queued shows up there as "其它" — the bucket is coarse.  This asks the exact
question instead: for every XL330 MicroDuck task, does an HD-1910 twin exist,
and is that twin in tonight's queue?

    python list_available_hd1910.py
"""
from __future__ import annotations

import json
from pathlib import Path

QUEUE = Path("D:/duck/share/night_queue_hd1910.json")


def main() -> int:
    import mjlab.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks

    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    queued = {job["task_id"] for job in queue["jobs"]}

    tasks = sorted(t for t in list_tasks() if "MicroDuck" in t)
    twins = {t for t in tasks if t.endswith("-HD1910")}
    plain = [t for t in tasks if not t.endswith("-HD1910")]

    available: list[tuple[str, str]] = []
    for task in plain:
        twin = task + "-HD1910"
        if twin not in twins:
            continue
        if twin in queued:
            continue
        available.append((task, twin))

    print(f"{len(tasks)} Microduck tasks · {len(twins)} HD-1910 twins · "
          f"{len(queued)} queued\n")
    print(f"{len(available)} HD-1910 families exist but are NOT queued:\n")

    buckets: dict[str, list[tuple[str, str]]] = {}
    for task, twin in available:
        if "-Feet-" in task:
            why = "另一只鸭子（Feet 机身）—— 需要新打印件"
        elif "-Backlash-" in task:
            why = "backlash 编码器 —— 没有 Feetech+backlash 执行器"
        elif "FromPick" in task:
            why = "热身起步族（从 GroundPick 起身）"
        elif "Rough" in task:
            why = "同一只鸭子、只换粗糙地面 —— 不需要新打印件"
        else:
            why = "其它"
        buckets.setdefault(why, []).append((task, twin))

    for why, items in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        print(f"[{len(items)}] {why}")
        for task, twin in items:
            print(f"     {twin}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
