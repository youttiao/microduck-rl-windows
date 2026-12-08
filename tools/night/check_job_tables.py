#!/usr/bin/env python3
"""Cross-check the job tables in docs/训练作业清单.md against the live env configs.

The checklist says its three tables were generated from TASKS.json and that every period in
them was checked against `microduck_rl/scripts/phase_recipe.py --all`, "两边一致". TASKS.json and
`tools/introspect_tasks.py` are not on this machine, so `--all` cannot run here. This script
does the same check from the other direction: it reads the task ids out of the tables and asks
the LIVE code for each recipe.

    python check_job_tables.py                    # report, exit 1 on a real mismatch
    python check_job_tables.py --json out.json    # also dump the rows as JSON

Three things are reported per row:

* **T** — the motion duration the table shows against the one the code derives.
* **period** — the table's "相位周期 = 安装周期" against `recipe.period_s`. The code's number is
  the one the publisher writes into `command.period_s`, so it is the one the user must type into
  `robotd.toml`. The tables round it to three decimals and pad with zeros, which makes the
  column look like the six-decimal number the doc demands ("六位小数，一个字都别改").
* **repo** — the Hub repo name, against `gen_job_tables.repo_name()`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DUCK = Path(__file__).resolve().parents[2]
DOC = DUCK / "share" / "microduck-rl-workspace" / "docs" / "训练作业清单.md"
RL = DUCK / "repos" / "microduck_rl"
TABLES = DUCK / "share" / "microduck-rl-workspace" / "tools"

sys.path.insert(0, str(RL / "scripts"))
sys.path.insert(0, str(TABLES))


def parse_table(text: str, key: str) -> tuple[list[str], list[list[str]]]:
    """The header cells and the body rows of one marked table."""
    start, end = f"<!-- table:{key} -->", f"<!-- /table:{key} -->"
    match = re.search(re.escape(start) + r"(.*?)" + re.escape(end), text, re.S)
    if not match:
        raise SystemExit(f"error: the markers for table {key} are not in {DOC}")
    lines = [ln.strip() for ln in match.group(1).strip().splitlines() if ln.strip().startswith("|")]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    return header, rows


def load_rows() -> list[dict]:
    """Every job row in the three tables, as dicts."""
    text = DOC.read_text(encoding="utf-8")
    out: list[dict] = []
    for key in ("A", "B", "C"):
        header, rows = parse_table(text, key)
        for cells in rows:
            row = dict(zip(header, cells))
            out.append({
                "table": key,
                "task_id": row["任务 ID"],
                "T": float(row["动作时长 T (s)"]) if "动作时长 T (s)" in row else None,
                "period_table": float(row["相位周期 = 安装周期 (s)"]),
                "iters": row["iters×envs"],
                "repo": row["仓库名"],
            })
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=None, help="dump the checked rows here")
    parser.add_argument("--tolerance", type=float, default=5e-4,
                        help="the tolerance phase_recipe.cross_check uses (default 5e-4)")
    args = parser.parse_args(argv)

    import phase_recipe as pr
    from gen_job_tables import repo_name

    rows = load_rows()
    bad = 0
    rounded = 0
    for row in rows:
        recipe = pr.recipe_for_task(row["task_id"])
        row["period_code"] = None if recipe is None else recipe.period_s
        row["T_code"] = None if recipe is None else recipe.motion_duration_s
        row["repo_code"] = repo_name(row["task_id"])
        row["problems"] = []

        if recipe is None:
            # A scripted class-C motion: the period is whatever the env cfg says, and the table
            # is the only statement about it on this machine. Nothing to compare against.
            row["problems"].append("scripted (no CSV) — period not checkable here")
            continue

        if row["T"] is not None and abs(row["T"] - recipe.motion_duration_s) > 1e-6:
            row["problems"].append(f"T: table {row['T']} vs code {recipe.motion_duration_s:.6f}")
        delta = abs(row["period_table"] - recipe.period_s)
        if delta > args.tolerance:
            row["problems"].append(
                f"period: table {row['period_table']:.6f} vs code {recipe.period_s:.6f} "
                f"(off by {delta:.6f})")
        elif delta > 0:
            rounded += 1
            row["problems"].append(
                f"period rounded: table {row['period_table']:.6f} vs code {recipe.period_s:.6f} "
                f"(off by {delta:.6f}, inside the {args.tolerance:g} tolerance)")
        if row["repo"] != row["repo_code"]:
            row["problems"].append(f"repo: table {row['repo']} vs generator {row['repo_code']}")

        if any(not p.startswith(("period rounded", "scripted")) for p in row["problems"]):
            bad += 1

    width = max(len(r["task_id"]) for r in rows)
    for row in rows:
        code = "—  (scripted)" if row["period_code"] is None else f"{row['period_code']:.6f}"
        print(f"[{row['table']}] {row['task_id']:<{width}}  table {row['period_table']:>10.6f}"
              f"  code {code:>12}  {row['iters']}")
        for problem in row["problems"]:
            print(f"      - {problem}")

    print()
    print(f"{len(rows)} rows checked · {bad} real mismatch(es) · "
          f"{rounded} period(s) rounded to 3 decimals but inside tolerance")

    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
