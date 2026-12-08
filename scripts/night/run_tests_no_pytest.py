#!/usr/bin/env python3
"""Run the training repo's tests without pytest.

The training venv has no pytest (and no pip to install one), but the tests
are plain functions with `pytest.mark.parametrize` and `pytest.approx`. This
puts a small stand-in `pytest` module in front of them, expands the
parametrized cases and runs each one, so the assertions actually execute.

Only the CPU tests can run this way; a test that needs CUDA says so and is
reported as skipped.

    python run_tests_no_pytest.py tests/test_hd1910_cfg.py
"""
from __future__ import annotations

import importlib.util
import math
import sys
import traceback
import types
from pathlib import Path


class _Approx:
    def __init__(self, value: float, rel: float = 1e-6, abs: float = 1e-12):
        self.value = value
        self.rel = rel
        self.abs = abs

    def __eq__(self, other) -> bool:
        if isinstance(other, _Approx):
            other = other.value
        return math.isclose(float(other), float(self.value), rel_tol=self.rel, abs_tol=self.abs)

    def __repr__(self) -> str:
        return f"approx({self.value})"


class _Mark:
    def parametrize(self, argnames, argvalues, **kwargs):
        names = [a.strip() for a in argnames.split(",")] if isinstance(argnames, str) else list(argnames)

        def deco(func):
            cases = getattr(func, "_parametrize", [])
            cases.append((names, list(argvalues)))
            func._parametrize = cases
            return func

        return deco

    def skipif(self, condition, reason: str = ""):
        def deco(func):
            if condition:
                func._skip = reason or "skipped"
            return func

        return deco


def install_fake_pytest() -> None:
    module = types.ModuleType("pytest")
    module.approx = lambda value, rel=1e-6, abs=1e-12: _Approx(value, rel, abs)
    module.mark = _Mark()
    module.raises = None
    sys.modules["pytest"] = module


def cases_for(func) -> list[tuple[dict, str]]:
    """(kwargs, label) for every parameter combination of one test."""
    marks = getattr(func, "_parametrize", [])
    combos: list[dict] = [{}]
    labels: list[str] = [""]
    for names, values in reversed(marks):
        new_combos, new_labels = [], []
        for combo, label in zip(combos, labels):
            for value in values:
                vals = value if len(names) > 1 else (value,)
                d = dict(combo)
                d.update(dict(zip(names, vals)))
                new_combos.append(d)
                new_labels.append(f"{label}[{','.join(str(v) for v in vals)}]")
        combos, labels = new_combos, new_labels
    return list(zip(combos, labels))


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: run_tests_no_pytest.py <test file> [...]")
        return 2
    install_fake_pytest()
    passed = failed = skipped = 0
    failures: list[tuple[str, str]] = []
    for path in argv:
        p = Path(path)
        if not p.is_absolute():
            p = Path("D:/duck/repos/microduck_rl") / p
        if not p.is_file():
            print(f"missing: {p}")
            failed += 1
            failures.append((str(p), "file not found"))
            continue
        spec = importlib.util.spec_from_file_location(p.stem, p)
        module = importlib.util.module_from_spec(spec)
        sys.modules[p.stem] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            print(f"!! could not import {p.name}")
            traceback.print_exc()
            failed += 1
            failures.append((p.name, "import error"))
            continue
        for name in sorted(dir(module)):
            if not name.startswith("test_"):
                continue
            func = getattr(module, name)
            if not callable(func):
                continue
            if getattr(func, "_skip", None):
                skipped += 1
                print(f"  SKIP {p.name}::{name} ({func._skip})")
                continue
            for kwargs, label in cases_for(func):
                ident = f"{p.name}::{name}{label}"
                try:
                    func(**kwargs)
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    failures.append((ident, f"{type(exc).__name__}: {exc}"))
                    print(f"  FAIL {ident}")
                    print("       " + str(exc).splitlines()[0][:160])
                else:
                    passed += 1
                    print(f"  ok   {ident}")
    print(f"\n{passed} passed · {failed} failed · {skipped} skipped")
    if failures:
        print("\nfailures:")
        for ident, why in failures:
            print(f"  {ident}: {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
