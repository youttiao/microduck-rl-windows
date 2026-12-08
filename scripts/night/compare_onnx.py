#!/usr/bin/env python3
"""Do these two ONNX files carry the same thing?

The run directory's `.onnx` is written in place by the training loop; the
queue's export step writes its own copy with `scripts/export.py`. They differ
in size, so this prints what is inside each: the graph's inputs and outputs,
the initializers (the observation normalizer lives there) and the node list.

    python compare_onnx.py <a.onnx> <b.onnx>
"""
from __future__ import annotations

import sys

import onnx


def describe(path: str) -> dict:
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    inits = sorted(i.name for i in graph.initializer)
    nodes = [(n.op_type, n.name) for n in graph.node]
    return {
        "file": path,
        "ir_version": model.ir_version,
        "producer": f"{model.producer_name} {model.producer_version}",
        "inputs": [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim])
                   for i in graph.input],
        "outputs": [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim])
                    for o in graph.output],
        "initializers": inits,
        "nodes": nodes,
        "metadata": {p.key: p.value for p in model.metadata_props},
    }


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: compare_onnx.py <a.onnx> [b.onnx]")
        return 2
    out = [describe(p) for p in argv]
    for d in out:
        print(f"\n=== {d['file']} ===")
        print(f"  ir {d['ir_version']}  producer {d['producer']}")
        print(f"  inputs : {d['inputs']}")
        print(f"  outputs: {d['outputs']}")
        print(f"  metadata: {d['metadata']}")
        print(f"  initializers ({len(d['initializers'])}): {d['initializers']}")
        print(f"  nodes ({len(d['nodes'])}): {d['nodes']}")
    if len(out) == 2:
        a, b = out
        same = a["initializers"] == b["initializers"] and a["nodes"] == b["nodes"]
        print(f"\n=== the two files are {'identical in structure' if same else 'DIFFERENT'} ===")
        if not same:
            only_a = [n for n in a["nodes"] if n not in b["nodes"]]
            only_b = [n for n in b["nodes"] if n not in a["nodes"]]
            print(f"  only in {a['file']}: {only_a}")
            print(f"  only in {b['file']}: {only_b}")
            print(f"  initializers only in a: {[i for i in a['initializers'] if i not in b['initializers']]}")
            print(f"  initializers only in b: {[i for i in b['initializers'] if i not in a['initializers']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
