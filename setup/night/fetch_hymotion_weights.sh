#!/usr/bin/env bash
# 从 ModelScope 拉取 HY-Motion-1.0 推理所需的全部权重 (国内带宽 ~40MB/s, 比 HF 快 100x)
#
# 用法: bash fetch_hymotion_weights.sh [目标 ckpts 目录]
#   默认: D:/duck/repos/HY-Motion-1.0/ckpts
#
# 落盘布局 (与 hymotion 代码里的 USE_HF_MODELS=0 路径一致):
#   <ckpts>/tencent/HY-Motion-1.0-Lite/{config.yml, latest.ckpt}
#   <ckpts>/Qwen3-8B/*                     文本编码器 (bf16 原版, 运行时再量化)
#   <ckpts>/clip-vit-large-patch14/*       句向量编码器

set -u

CKPT_ROOT="${1:-D:/duck/repos/HY-Motion-1.0/ckpts}"
MS="https://modelscope.cn/models"

get() { # get <repo> <path-in-repo> <dest>
  local url="$MS/$1/resolve/master/$2"
  local dest="$3"
  if [ -s "$dest" ]; then
    echo "[skip] $dest already exists"
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  echo "[get ] $2 -> $dest"
  curl -fL --retry 5 --retry-delay 3 --connect-timeout 20 -o "$dest.part" "$url" || {
    echo "[FAIL] $url"; rm -f "$dest.part"; return 1
  }
  mv "$dest.part" "$dest"
}

# --- 1. 动作生成模型 (Lite 版 1.84GB) ---
get "Tencent-Hunyuan/HY-Motion-1.0" "HY-Motion-1.0-Lite/config.yml"  "$CKPT_ROOT/tencent/HY-Motion-1.0-Lite/config.yml"
get "Tencent-Hunyuan/HY-Motion-1.0" "HY-Motion-1.0-Lite/latest.ckpt" "$CKPT_ROOT/tencent/HY-Motion-1.0-Lite/latest.ckpt"

# --- 2. Qwen3-8B 文本编码器 (~16.4GB) ---
for f in config.json generation_config.json merges.txt model-00001-of-00005.safetensors \
         model-00002-of-00005.safetensors model-00003-of-00005.safetensors \
         model-00004-of-00005.safetensors model-00005-of-00005.safetensors \
         model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json; do
  get "Qwen/Qwen3-8B" "$f" "$CKPT_ROOT/Qwen3-8B/$f"
done

# --- 3. CLIP ViT-L/14 句向量编码器 (~1.7GB) ---
for f in config.json merges.txt model.safetensors preprocessor_config.json \
         special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
  get "AI-ModelScope/clip-vit-large-patch14" "$f" "$CKPT_ROOT/clip-vit-large-patch14/$f"
done

echo "=== done ==="
du -sh "$CKPT_ROOT"/* 2>/dev/null
