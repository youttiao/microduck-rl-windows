#!/usr/bin/env python3
"""Which scene does each published policy run in, and can it be exported?

The exporter refuses any scene with primitive geoms it does not handle, so this
answers "will the full export go through" before spending minutes on it.

    python D:\\duck\\share\\tools\\probe_replay_scenes.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

DUCK = Path("D:/duck")
SIM = DUCK / "repos" / "microduck-sim"

sys.path.insert(0, str(SIM))

import mujoco  # noqa: E402

from md_sim.policy import load_spec  # noqa: E402
from md_sim.render import _build_model  # noqa: E402


def main() -> int:
    targets = json.loads((DUCK / "share" / "replay_targets.json").read_text(encoding="utf-8"))
    scenes = Counter()
    for target in targets:
        slug = target["slug"]
        spec = load_spec(slug, Path("missing.onnx"), None)
        model, _data, _bam = _build_model(spec)
        kinds = Counter(int(model.geom_type[g]) for g in range(model.ngeom))
        mesh = kinds[int(mujoco.mjtGeom.mjGEOM_MESH)]
        plane = kinds[int(mujoco.mjtGeom.mjGEOM_PLANE)]
        other = {k: v for k, v in kinds.items()
                 if k not in (int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_PLANE))}
        scenes[spec.scene] += 1
        print(f"{slug:<38} scene={spec.scene:<8} class={spec.install_class} "
              f"period={spec.period_s} T={spec.duration_s} "
              f"nbody={model.nbody} ngeom={model.ngeom} mesh={mesh} plane={plane} "
              f"other={other or '-'}")
    print(f"\nscenes: {dict(scenes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
