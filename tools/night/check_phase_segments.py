#!/usr/bin/env python3
"""Check the scripted class-C phase segments against the daemon's hand-back at phi = 0.7.

The 12 scripted class-C tasks (GroundGrasp / GroundPick / RollerCrouch / Spin) have no motion CSV:
their move is a set of phase gates written in the env cfg. The daemon takes the policy back at
phi = 0.7 (`robotd-params`' DEFAULT_GROUND_PICK_END_PHASE, no config key), so **the last action
event has to be over, and the duck standing, before 0.7**.

This reads the gates out of the BUILT env cfg (`load_env_cfg`), not out of the module constants,
so it reports what training actually uses — including any per-variant override.

    python D:\\duck\\share\\tools\\check_phase_segments.py
    python D:\\duck\\share\\tools\\check_phase_segments.py --tasks D:\\duck\\share\\TASKS_hd1910.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.tasks.registry import load_env_cfg

END_PHASE = 0.7
TASKS_JSON = Path("D:/duck/share/TASKS.json")

# The 12 scripted class-C tasks, and the gate that ends each family's move — named as the BUILT cfg
# spells it, which is not always the module constant's name (GroundGrasp's `RETURN_END` reaches the
# cfg as `rise_end`).
FAMILY_LAST_GATE = {
    "GroundGrasp": "rise_end",
    "GroundPick": "rise_end",
    "RollerCrouch": "rise_end",
    "Spin": "brake_end",
}

# A phase gate: a name that ends in a gate word, holding a fraction of the cycle.
GATE = re.compile(r"(end|start|at|from|until|gate)$", re.I)


def walk(obj, path: str, out: list[tuple[str, str, float]], seen: set[int]) -> None:
    """Every (path, key, value) in the cfg where a phase-gate name holds a fraction in [0, 1]."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, dict):
        items = obj.items()
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        items = [(f.name, getattr(obj, f.name, None)) for f in dataclasses.fields(obj)]
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            walk(v, f"{path}[{i}]", out, seen)
        return
    else:
        return
    for key, value in items:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if GATE.search(str(key)) and 0.0 <= float(value) <= 1.0:
                out.append((path, str(key), float(value)))
        else:
            walk(value, f"{path}.{key}" if path else str(key), out, seen)


def family(task_id: str) -> str | None:
    name = task_id.removeprefix("Mjlab-")
    for fam in FAMILY_LAST_GATE:
        if name.startswith(fam + "-"):
            return fam
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--tasks", type=Path, default=TASKS_JSON,
                    help="which TASKS.json to read the class-C list from")
    args = ap.parse_args(argv)

    tasks = [t["task_id"] for t in json.loads(args.tasks.read_text(encoding="utf-8"))["tasks"]
             if t["class"] == "C" and family(t["task_id"])]
    tasks.sort()

    rows = []
    bad = 0
    for task_id in tasks:
        fam = family(task_id)
        cfg = load_env_cfg(task_id, play=False)
        gates: list[tuple[str, str, float]] = []
        walk(cfg, "", gates, set())
        # Deduplicate: the same gate is repeated across reward / observation terms.
        uniq = sorted({(k, v) for _, k, v in gates}, key=lambda kv: (kv[1], kv[0]))
        last_gate = FAMILY_LAST_GATE[fam]
        last = max((v for k, v in uniq if k == last_gate), default=None)
        overall = max((v for _, v in uniq), default=None)
        worst_key = max(uniq, key=lambda kv: kv[1])[0] if uniq else None
        period = getattr(cfg.commands.get("twist"), "period", None)
        ok = last is not None and last < END_PHASE and overall is not None and overall < END_PHASE
        if not ok:
            bad += 1
        rows.append({
            "task_id": task_id, "family": fam, "period_s": period,
            "last_gate": last_gate, "last_gate_phase": last,
            "max_gate_phase": overall, "max_gate_name": worst_key,
            "all_gates": {k: v for k, v in uniq}, "ok": ok,
        })

    width = max(len(r["task_id"]) for r in rows)

    def num(value) -> str:
        return "   —   " if value is None else f"{value:>7.4f}"

    print(f"{'task':<{width}}  {'period':>7}  {'last gate':<12} {'phase':>7}  {'max gate':<12} "
          f"{'phase':>7}  verdict")
    for r in rows:
        print(f"{r['task_id']:<{width}}  {r['period_s']:>7.3f}  {r['last_gate']:<12} "
              f"{num(r['last_gate_phase'])}  {str(r['max_gate_name']):<12} "
              f"{num(r['max_gate_phase'])}  {'OK' if r['ok'] else 'FAIL'}")
    print()
    print(f"{len(rows)} scripted class-C tasks · hand-back at phi = {END_PHASE} · {bad} failing")
    print("gates read from the built env cfg (load_env_cfg), deduplicated across terms:")
    for fam in FAMILY_LAST_GATE:
        sample = next(r for r in rows if r["family"] == fam)
        gates = ", ".join(f"{k}={v:g}" for k, v in sorted(sample["all_gates"].items(),
                                                           key=lambda kv: kv[1]))
        print(f"  {fam:<12} {gates}")

    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
