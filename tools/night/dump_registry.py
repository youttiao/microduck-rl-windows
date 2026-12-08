#!/usr/bin/env python3
"""Dump the live task registry: ids, rl cfg, env cfg phase numbers. Read-only."""

from __future__ import annotations

import json
import sys

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

out = []
for task in list_tasks():
    rec: dict = {"task_id": task}
    try:
        rl = load_rl_cfg(task)
        rec["experiment_name"] = rl.experiment_name
        rec["max_iterations"] = rl.max_iterations
        rec["num_envs"] = getattr(rl, "num_envs", None)
    except Exception as exc:  # noqa: BLE001
        rec["rl_error"] = f"{type(exc).__name__}: {exc}"
    try:
        cfg = load_env_cfg(task, play=False)
        rec["episode_length_s"] = float(cfg.episode_length_s)
        rec["scene_num_envs"] = cfg.scene.num_envs
        tw = cfg.commands.get("twist") if hasattr(cfg.commands, "get") else None
        if tw is not None:
            rec["twist_period"] = getattr(tw, "period", None)
    except Exception as exc:  # noqa: BLE001
        rec["env_error"] = f"{type(exc).__name__}: {exc}"
    out.append(rec)

json.dump(out, open(r"D:\duck\share\registry_dump.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"wrote {len(out)} tasks")
