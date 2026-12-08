#!/usr/bin/env python3
"""Check an exported ONNX: observation width, action width, and that it runs.

    python check_onnx_dims.py <file.onnx> [<file.onnx> ...]
"""

from __future__ import annotations

import sys
from pathlib import Path


def dims(value_info) -> list:
    shape = []
    for d in value_info.type.tensor_type.shape.dim:
        shape.append(d.dim_value if d.HasField("dim_value") else d.dim_param)
    return shape


def main(argv: list[str]) -> int:
    import numpy as np
    import onnx

    ok = True
    for name in argv:
        path = Path(name)
        model = onnx.load(str(path))
        graph = model.graph
        ins = [(i.name, dims(i)) for i in graph.input]
        outs = [(o.name, dims(o)) for o in graph.output]
        obs_shape = ins[0][1]
        act_shape = outs[0][1]
        # the normalizer is baked in as a first layer of constant initializers
        consts = {init.name: list(init.dims) for init in graph.initializer}
        baked = [n for n, d in consts.items() if "normal" in n.lower() or "mean" in n.lower()
                 or "std" in n.lower() or "scale" in n.lower()]
        print(f"{path.name}")
        print(f"  input  {ins[0][0]}  {obs_shape}")
        print(f"  output {outs[0][0]}  {act_shape}")
        print(f"  baked-in normalizer constants: {len(baked)} {baked[:4]}")
        if len(obs_shape) != 2 or obs_shape[1] != 61:
            print("  FAIL: the observation is not 61 wide")
            ok = False
        if len(act_shape) != 2 or act_shape[1] != 14:
            print("  FAIL: the action is not 14 wide")
            ok = False
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            obs = np.zeros((1, 61), dtype=np.float32)
            out = sess.run(None, {sess.get_inputs()[0].name: obs})[0]
            print(f"  ran: output {out.shape}, finite={np.isfinite(out).all()}")
            if not np.isfinite(out).all():
                print("  FAIL: the output has NaN/inf")
                ok = False
        except ImportError:
            print("  (onnxruntime not in this venv — skipped the run)")
        print()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
