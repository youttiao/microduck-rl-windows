"""int4 量化器的逐步调试: 打包 -> 解包 -> 反量化, 逐环节对比。"""

import os
import sys

sys.path.insert(0, r"D:\duck\src\HY-Motion-1.0")

import torch

from hymotion.network.text_encoders.quant_llm import quantize_weight

torch.manual_seed(0)
w = (torch.randn(4, 16) * 0.02).double()
bits, group = 4, 8

out_features, in_features = w.shape
n_groups = in_features // group

wg = w.reshape(out_features, n_groups, group)
scale = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
q = torch.round(wg / scale).clamp_(-8, 7).to(torch.int8) + 8
print("q (uint 0..15), row0:", q[0, 0].tolist())

qu = q.to(torch.uint8).reshape(out_features, n_groups, group // 2, 2)
packed = qu[..., 0] | (qu[..., 1] << 4)
packed = packed.reshape(out_features, in_features // 2)
print("packed row0:", packed[0].tolist())

lo = (packed & 0x0F).to(torch.float64)
hi = (packed >> 4).to(torch.float64)
un = torch.stack((lo, hi), dim=-1).reshape(out_features, n_groups, group)
print("unpacked row0:", un[0, 0].tolist())

signed = torch.where(un > 7.0, un - 16.0, un - 8.0)
print("signed  row0:", signed[0, 0].tolist())
print("expect row0:", (q[0, 0].to(torch.float64) - 8).tolist())

deq_manual = signed * scale.squeeze(-1).unsqueeze(-1)
print("deq_manual row0:", [round(v, 6) for v in deq_manual[0, 0].tolist()])
print("original row0:", [round(v, 6) for v in w[0, :group].tolist()])

ql = quantize_weight(w, bits=bits, group_size=group, compute_dtype=torch.float64)
print("module qweight row0:", ql.qweight[0].tolist())
print("module scale row0:", [round(v, 8) for v in ql.scale[0].tolist()])
deq = ql.dequantize()
print("module dequantize row0:", [round(v, 6) for v in deq[0, :group].tolist()])
rel = (deq - w).norm() / w.norm()
print("relative error:", rel.item())
