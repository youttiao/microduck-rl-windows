#!/usr/bin/env python3
"""Check that a failed refresh keeps the last good reading on the panel.

The site has no test suite, so this is the check: the Hub is a network
service, and one TLS handshake that ends early must not empty the board.

    python check_training_stale.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SITE = Path("D:/duck/repos/microduck-platform")
sys.path.insert(0, str(SITE))

from app import training  # noqa: E402  - the site package needs its repo on the path

SAMPLE = {
    "runs": [{
        "task_id": "Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910",
        "label": "flamingo v2 · ramp 奖励（HD-1910）",
        "iteration": 1500,
        "total_iters": 4500,
    }],
}


def fake_fetch(path: str, target: Path) -> str:
    """The first fetch works, every later one fails."""
    if training._cache.get("data") is None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(__import__("json").dumps(SAMPLE), encoding="utf-8")
        return "ok"
    return "error"


def main() -> int:
    training._fetch = fake_fetch
    training._cache.update({"at": 0.0, "data": None, "error": None, "stale": False})

    first = training.status()
    assert first and first["runs"][0]["iteration"] == 1500, first
    assert not training.status_is_stale(), "a fresh reading is not stale"
    print("a good fetch gives the run: it 1500")

    failed = training.status(force=True)
    assert failed and failed["runs"][0]["iteration"] == 1500, "the panel must keep the last reading"
    assert training.status_is_stale(), "the panel must say the reading is old"
    assert training.status_error(), "the panel must say why"
    print(f"a failed fetch keeps the reading and flags it: {training.status_error()}")
    print("stale =", training.status_is_stale())

    training._cache.update({"at": 0.0, "data": None, "error": None, "stale": False})
    training._fetch = lambda path, target: "missing"
    assert training.status() is None, "with nothing cached there is nothing to show"
    assert not training.status_is_stale(), "nothing cached is not stale"
    print("with nothing cached the panel says so instead of pretending")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
