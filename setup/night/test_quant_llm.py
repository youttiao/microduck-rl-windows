"""单独验一下量化加载器: 能加载、能前向、占多少显存、精度损失多大。

用法:
  python test_quant_llm.py --repo D:/duck/repos/HY-Motion-1.0 --bits 4
"""

import argparse
import os
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="HY-Motion-1.0 仓库目录")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    sys.path.insert(0, repo)

    import torch
    from transformers import AutoTokenizer

    from hymotion.network.text_encoders.quant_llm import load_quantized_llm

    qwen = os.path.join(repo, "ckpts", "Qwen3-8B")
    device = args.device

    prompts = [
        "a person walks forward and waves their right hand",
        "a person squats down then jumps up",
    ]

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = load_quantized_llm(qwen, bits=args.bits, device=device)
    print(f"load: {time.time() - t0:.1f}s")
    print(
        f"VRAM after load: {torch.cuda.memory_allocated() / 1e9:.2f} GB "
        f"(peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB)"
    )

    tok = AutoTokenizer.from_pretrained(qwen)
    system = "Describe the human motion in detail."
    texts = [
        tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        for p in prompts
    ]
    enc = tok(texts, return_tensors="pt", padding="max_length", truncation=True, max_length=200)
    enc = {k: v.to(device) for k, v in enc.items()}

    t0 = time.time()
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    torch.cuda.synchronize()
    print(f"forward: {time.time() - t0:.2f}s")

    h = out.hidden_states[-1]
    print(f"hidden_states[-1]: shape={tuple(h.shape)} dtype={h.dtype}")
    print(
        f"VRAM after forward: {torch.cuda.memory_allocated() / 1e9:.2f} GB "
        f"(peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB)"
    )
    print(
        "finite:", torch.isfinite(h).all().item(),
        "mean:", h.float().mean().item(),
        "std:", h.float().std().item(),
    )

    save_path = os.path.join(repo, "runs", f"quant_ctxt_b{args.bits}.pt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(h.detach().float().cpu(), save_path)
    print("saved:", save_path)


if __name__ == "__main__":
    main()
