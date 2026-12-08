#!/usr/bin/env python3
"""Check what install class the publisher derives for a task.

`publish_from_run.py` decides the manifest's shape (episodic / perpetual / phase /
posture-flag) from the task's own env config. The flamingo used to come out as a
one-shot skill, which is NOT what the published XL330 flamingo is: it is a
perpetual policy in the `walk` slot with a constant command. This prints the class
for a handful of tasks so the shapes can be compared with what is published.

Runs with CUDA hidden: the registry import must not take VRAM from the night
queue's two training jobs.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(r"D:\duck\repos\microduck_rl\scripts\publish_from_run.py")


def load():
    spec = importlib.util.spec_from_file_location("publish_from_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["publish_from_run"] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str]) -> int:
    pfr = load()
    for task in argv:
        try:
            klass, facts = pfr.classify_task(task)
        except Exception as exc:  # noqa: BLE001 - a task we cannot load is an answer too
            print(f"{task}: ERROR {exc}")
            continue
        print(f"{task}: class={klass} facts={facts}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
