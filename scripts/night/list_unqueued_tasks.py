#!/usr/bin/env python3
"""Which registered Microduck tasks are NOT in tonight's queue, and why?

The user asked for more policies trained on the new servo, on official parts
only, and explicitly not the ones that would need a newly printed structure.
So the interesting question is: of the tasks the registry knows, which ones
did the night queue leave out, and is the reason "needs new plastic" (fine to
skip) or just "did not fit in the night" (worth adding)?

    python list_unqueued_tasks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

QUEUE = Path("D:/duck/share/night_queue_hd1910.json")


def main() -> int:
    import mjlab.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks

    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    queued = {job["task_id"] for job in queue["jobs"]}

    tasks = [t for t in list_tasks() if "MicroDuck" in t]
    twins = [t for t in tasks if t.endswith("-HD1910")]
    plain = [t for t in tasks if not t.endswith("-HD1910")]

    print(f"{len(tasks)} Microduck tasks · {len(twins)} HD-1910 twins · {len(queued)} queued\n")

    def reason(task: str) -> str:
        if "-Backlash-" in task:
            return "backlash encoder — 没有 Feetech+backlash 执行器，跳过"
        if "Feet" in task:
            return "另一只鸭子（Feet 机身）—— 需要新打印件，按你的要求跳过"
        if "FromPick" in task:
            return "热身起步的族 —— 孪生版从零训练，但不在今晚的清单里"
        if "Rough" in task:
            return "同一只鸭子、只是地面变粗糙 —— 不需要新打印件，可以排"
        return "其它"

    buckets: dict[str, list[str]] = {}
    for task in sorted(plain):
        if task in queued:
            continue
        buckets.setdefault(reason(task), []).append(task)

    for why, items in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        print(f"[{len(items)}] {why}")
        for item in items:
            print(f"     {item}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
