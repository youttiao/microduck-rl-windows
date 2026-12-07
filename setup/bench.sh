#!/usr/bin/env bash
# MicroDuck on Apple Silicon — what actually works, and how fast.
# Usage: ./bench.sh [TASK_ID]
set -uo pipefail

TASK="${1:-Mjlab-Velocity-Flat-MicroDuck}"
REPO="/Users/argo/100-Vibe/microduck/microduck_rl"
cd "$REPO" || exit 1

export CUDA_VISIBLE_DEVICES=""   # mjlab 1.3.0 -> device="cpu"
export PYTORCH_ENABLE_MPS_FALLBACK=0
export WANDB_MODE=disabled       # no wandb login on this machine

hr() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }

hr "0. device / torch"
uv run --no-sync python -c "
import torch, warp as wp
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mps', torch.backends.mps.is_available())
print('warp', wp.__version__, '| devices', [str(d) for d in wp.get_devices()])
" 2>&1 | tail -5

hr "1. task registry (list-envs)"
uv run --no-sync list-envs 2>&1 | tail -15

hr "2. smoke test — 64 envs / 5 iters"
time uv run --no-sync train "$TASK" --env.scene.num-envs 64 --agent.max_iterations 5 2>&1 | tail -30

hr "3. throughput — 64 envs / 20 iters"
time uv run --no-sync train "$TASK" --env.scene.num-envs 64 --agent.max_iterations 20 2>&1 | tail -12

hr "4. throughput — 512 envs / 10 iters"
time uv run --no-sync train "$TASK" --env.scene.num-envs 512 --agent.max_iterations 10 2>&1 | tail -12
