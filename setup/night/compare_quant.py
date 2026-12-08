"""对比 int4 / int8 / bf16 三档的文本编码结果。

bf16 是参照 (未量化), 所以:
  - cos(int8, bf16) 反映的是"任何量化带来的扰动"
  - cos(int4, bf16) 反映的是 int4 的实际误差
两者接近 -> int4 没有明显额外损失。
"""

import sys

import torch

files = {
    "int4": r"D:\duck\runs\hymotion\ctxt_b4.pt",
    "int8": r"D:\duck\runs\hymotion\ctxt_b8.pt",
    "bf16": r"D:\duck\runs\hymotion\ctxt_bf16.pt",
}

data = {}
for name, path in files.items():
    try:
        d = torch.load(path, weights_only=False)
        data[name] = d["hidden"].float().reshape(d["hidden"].shape[0], -1)
        print(f"loaded {name}: {tuple(d['hidden'].shape)}")
    except Exception as e:
        print(f"!! {name} 读不了: {e}")
        sys.exit(1)

print()
ref = data["bf16"]
print(f"{'量化':<8}{'cos vs bf16 (每条提示词)':<46}{'相对 L2 误差':>14}{'最大绝对差':>12}")
for name in ("int8", "int4"):
    x = data[name]
    cos = torch.nn.functional.cosine_similarity(x, ref, dim=1)
    rel = ((x - ref).norm() / ref.norm()).item()
    print(
        f"{name:<8}"
        f"{str([round(c, 4) for c in cos.tolist()]):<46}"
        f"{rel:>14.4f}{((x - ref).abs().max().item()):>12.3f}"
    )

# 逐元素看: 有效 token 部分 (前若干 token 是模板, 后面是 prompt)
print("\nint4 vs int8 (两个量化档之间):")
c = torch.nn.functional.cosine_similarity(data["int4"], data["int8"], dim=1)
print(f"  cos = {[round(v, 4) for v in c.tolist()]}")
print(f"  相对 L2 误差 = {((data['int4'] - data['int8']).norm() / data['int8'].norm()).item():.4f}")
