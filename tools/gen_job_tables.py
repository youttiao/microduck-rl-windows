#!/usr/bin/env python3
"""Regenerate the job tables in docs/训练作业清单.md from TASKS.json.

The tables are the part of the checklist that has to be RIGHT: the phase period in them is
the number the reader types into `robotd.toml`, and the daemon does not validate it. So they
are generated, not typed.

    python tools/gen_job_tables.py                       # ../TASKS.json -> docs/训练作业清单.md
    python tools/gen_job_tables.py --tasks path.json     # a different TASKS.json
    python tools/gen_job_tables.py --check               # fail if the doc is out of date

TASKS.json is produced by `tools/introspect_tasks.py` in the workspace above this repo, from
the live env configs — so the numbers come from the code the 5080 is about to train.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "训练作业清单.md"

# The three families, in the order the checklist runs them.
CMU = re.compile(r"^Mjlab-Expressive-Cmu")
EXPRESSIVE = re.compile(r"^Mjlab-Expressive-")


def repo_name(task_id: str) -> str:
    """The Hub repo a published policy goes into: the task id, lowercase, without the
    `Mjlab-`/`-MicroDuck` wrappers. The expressive family keeps its middle name, so the
    repos read `microduck-expressive-cmu43t01walk`."""
    slug = task_id
    for prefix in ("Mjlab-Expressive-", "Mjlab-"):
        if slug.startswith(prefix):
            slug = slug[len(prefix):]
            break
    if slug.endswith("-MicroDuck"):
        slug = slug[: -len("-MicroDuck")]
    family = "expressive-" if task_id.startswith("Mjlab-Expressive-") else ""
    return f"microduck-{family}{slug.lower()}"


def number(value, decimals: int | None = None) -> str:
    """A number as the table shows it: six decimals for the period (it is the number the
    reader copies into robotd.toml), plain for the rest."""
    if value is None:
        return ""
    if decimals is None:
        return f"{value:g}"
    return f"{float(value):.{decimals}f}"


def table(rows: list[dict], columns: list[tuple[str, str, str]]) -> str:
    """A markdown table. Each column is (header, alignment, key)."""
    out = ["| " + " | ".join(h for h, _, _ in columns) + " |",
           "|" + "|".join(a for _, a, _ in columns) + "|"]
    for i, row in enumerate(rows, 1):
        cells = []
        for header, _, key in columns:
            if key == "#":
                cells.append(str(i))
            elif key == "iters":
                cells.append(f"{row['train_iters']}×{row['train_envs']}")
            elif key == "ground_pick_period_s":
                cells.append(number(row.get(key), 6))
            elif isinstance(row.get(key), str):
                cells.append(row[key])
            else:
                cells.append(number(row.get(key)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def build(tasks: list[dict]) -> dict[str, str]:
    """The three tables, as markdown."""
    expressive = [t for t in tasks if t["task_id"].startswith("Mjlab-Expressive-")]
    cmu = [t for t in expressive if CMU.match(t["task_id"])]
    other = [t for t in expressive if not CMU.match(t["task_id"])]
    scripted = [t for t in tasks if t["class"] == "C" and not EXPRESSIVE.match(t["task_id"])]

    motion_columns = [
        ("#", "---:", "#"),
        ("任务 ID", "---", "task_id"),
        ("动作时长 T (s)", "---:", "manifest_duration_s"),
        ("相位周期 = 安装周期 (s)", "---:", "ground_pick_period_s"),
        ("iters×envs", "---:", "iters"),
        ("仓库名", "---", "repo"),
    ]

    def with_repo(rows: list[dict]) -> list[dict]:
        return [{**r, "repo": repo_name(r["task_id"])} for r in rows]

    scripted_columns = [
        ("#", "---:", "#"),
        ("任务 ID", "---", "task_id"),
        ("相位周期 = 安装周期 (s)", "---:", "ground_pick_period_s"),
        ("iters×envs", "---:", "iters"),
        ("仓库名", "---", "repo"),
    ]

    return {
        "A": table(with_repo(cmu), motion_columns),
        "B": table(with_repo(other), motion_columns),
        "C": table(with_repo(scripted), scripted_columns),
    }


def splice(text: str, key: str, body: str) -> str:
    """Replace the block between the markers, so the prose around it stays."""
    start = f"<!-- table:{key} -->"
    end = f"<!-- /table:{key} -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        raise SystemExit(f"error: the markers for table {key} are not in {DOC}")
    return pattern.sub(start + "\n" + body.rstrip() + "\n" + end, text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=Path, default=REPO.parent / "TASKS.json")
    parser.add_argument("--check", action="store_true",
                        help="exit non-zero if the doc is out of date, without writing it")
    args = parser.parse_args(argv)

    if not args.tasks.is_file():
        print(f"error: {args.tasks} is not there — run tools/introspect_tasks.py first",
              file=sys.stderr)
        return 2
    data = json.loads(args.tasks.read_text(encoding="utf-8"))
    tables = build(data["tasks"])

    text = DOC.read_text(encoding="utf-8")
    updated = text
    for key, body in tables.items():
        updated = splice(updated, key, body)

    if args.check:
        if updated != text:
            print(f"error: {DOC} is out of date — run tools/gen_job_tables.py", file=sys.stderr)
            return 1
        print(f"{DOC} is up to date")
        return 0

    DOC.write_text(updated, encoding="utf-8")
    print(f"{DOC} updated from {args.tasks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
