#!/usr/bin/env python3
"""Run the repo's phase-window tests without pytest (the venv has none, and installing it would
need the network this machine does not reliably have).

Injects a minimal `pytest` stub (approx / mark.parametrize / raises) and calls every `test_*`
function in the given files, expanding parametrize arguments.

    python D:\\duck\\share\\tools\\run_tests_no_pytest.py <test_file> [<test_file> ...]
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import traceback
import types
from pathlib import Path


_abs = abs  # keep the builtin: the kwargs below are named rel= / abs=


class _Approx:
    def __init__(self, expected, rel=None, abs=None):  # noqa: A002
        self.expected = expected
        default = 1e-6 * max(1.0, _abs(expected) if isinstance(expected, (int, float)) else 1.0)
        self.tol = abs if abs is not None else (rel * max(1.0, _abs(expected)) if rel else default)

    def __eq__(self, other):
        return _abs(other - self.expected) <= self.tol

    def __repr__(self):
        return f"approx({self.expected})"


def _parametrize(argnames, argvalues, **kwargs):
    names = [n.strip() for n in argnames.split(",")] if isinstance(argnames, str) else list(argnames)

    def deco(fn):
        cases = getattr(fn, "_params", [])
        cases.append((names, list(argvalues)))
        fn._params = cases
        return fn

    return deco


class _Mark:
    parametrize = staticmethod(_parametrize)

    def __getattr__(self, name):
        def deco(*a, **k):
            if len(a) == 1 and callable(a[0]) and not k:
                return a[0]
            return lambda fn: fn
        return deco


def make_stub() -> types.ModuleType:
    mod = types.ModuleType("pytest")
    mod.approx = _Approx
    mod.mark = _Mark()
    mod.fixture = lambda *a, **k: (a[0] if len(a) == 1 and callable(a[0]) and not k
                                   else (lambda fn: fn))
    mod.skip = lambda *a, **k: None

    class _Raises:
        def __init__(self, exc):
            self.exc = exc

        def __enter__(self):
            return self

        def __exit__(self, t, v, tb):
            return t is not None and issubclass(t, self.exc)

    mod.raises = _Raises
    return mod


def run_file(path: Path) -> tuple[int, int, list[str]]:
    sys.modules["pytest"] = make_stub()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)

    passed = failed = 0
    errors: list[str] = []
    for name in sorted(vars(module)):
        fn = getattr(module, name)
        if not (name.startswith("test_") and callable(fn)):
            continue
        params = getattr(fn, "_params", [])
        if params:
            combos = []
            for names, values in params:
                rows = [v if isinstance(v, tuple) else (v,) for v in values]
                combos.append([dict(zip(names, r)) for r in rows])
            calls = [dict(pair) for pair in itertools.product(*combos)] if len(combos) > 1 \
                else combos[0]
        else:
            calls = [{}]
        for kwargs in calls:
            label = f"{path.name}::{name}" + (f"[{kwargs}]" if kwargs else "")
            try:
                fn(**kwargs)
                passed += 1
            except Exception:  # noqa: BLE001
                failed += 1
                errors.append(f"FAIL {label}\n{traceback.format_exc()}")
    return passed, failed, errors


def main(argv: list[str]) -> int:
    total_p = total_f = 0
    all_errors: list[str] = []
    for arg in argv:
        p, f, errs = run_file(Path(arg).resolve())
        total_p += p
        total_f += f
        all_errors += errs
        print(f"{Path(arg).name}: {p} passed, {f} failed")
    for e in all_errors:
        print()
        print(e)
    print(f"\nTOTAL: {total_p} passed, {total_f} failed")
    return 1 if total_f else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
