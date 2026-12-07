#!/usr/bin/env bash
# One-shot MicroDuck RL workspace bootstrap for macOS (Apple Silicon).
#
#   ./setup/bootstrap.sh                       # -> ~/100-Vibe/microduck
#   ./setup/bootstrap.sh --root ~/somewhere    # -> elsewhere
#
# What it does:
#   1. checks the prerequisites (git / uv / python 3.12)
#   2. clones the three repos (workspace + microduck_rl + microduck-challenges)
#   3. creates the venv and installs the training stack
#   4. downloads the official HF policies + training bundles
#   5. runs the environment self-check
#
# macOS specifics vs. the Windows bootstrap:
#   * no CUDA routing needed -- the upstream lock already resolves torch from
#     PyPI on darwin/arm64, which is the correct (CPU/MPS) build
#   * the `better-actuator-models` git dependency is fetched over a flaky
#     proxy: UV_HTTP_TIMEOUT is raised, and http.version is pinned to HTTP/1.1
#     because git's HTTP/2 transport gets cancelled mid-stream

set -euo pipefail

ROOT="${1:-$HOME/100-Vibe/microduck}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$HERE/.." && pwd)"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

say "0. prerequisites"
for tool in git uv; do
  command -v "$tool" >/dev/null 2>&1 || { echo "MISSING: $tool"; exit 1; }
  echo "  $tool: $($tool --version 2>&1 | head -1)"
done
command -v uv >/dev/null 2>&1 || true
if ! uv python list 2>/dev/null | grep -q "3\.12"; then
  echo "  installing python 3.12 via uv"
  uv python install 3.12
fi

mkdir -p "$ROOT"
say "1. repos"
cd "$ROOT"
[ -d microduck_rl ]            || git clone --filter=blob:none --single-branch --branch develop \
                                     https://github.com/youttiao/microduck_rl.git microduck_rl
[ -d microduck-challenges ]    || git clone https://github.com/youttiao/microduck-challenges.git
[ -d microduck-rl-windows ]    || git clone https://github.com/youttiao/microduck-rl-windows.git

say "2. venv + deps (this pulls ~600 MB the first time)"
cd "$ROOT/microduck_rl"
export UV_HTTP_TIMEOUT=600
export UV_HTTP_RETRIES=10
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.version GIT_CONFIG_VALUE_0=HTTP/1.1

# Direct PyPI is ~40 KB/s from mainland China; the aliyun mirror is ~1.5 MB/s.
# We install from the mirror but NEVER let the mirror into uv.lock -- `uv sync`
# would re-resolve the lock against it and break HF Jobs / other clones.
#   uv export -> uv pip install  keeps uv.lock byte-identical.
if [ "${USE_MIRROR:-1}" = "1" ]; then
  echo "  using the aliyun mirror for the download (uv.lock stays untouched)"
  uv export --frozen --no-dev --no-emit-project --format requirements.txt -o "$ROOT/req.txt"
  uv pip install --index-url https://mirrors.aliyun.com/pypi/simple \
                 --extra-index-url https://pypi.org/simple \
                 -r "$ROOT/req.txt"
  uv pip install -e . --no-deps
  uv pip install pytest
else
  uv sync --python 3.12
fi

say "2b. patch mujoco's macOS plugin rpath (upstream wheel bug)"
# mujoco 3.10.0's macOS wheel points its bundled plugins at
# @rpath/mujoco.framework/Versions/A/libmujoco.3.10.0.dylib but ships the library
# flat as mujoco/libmujoco.3.10.0.dylib -- so `import mujoco` dies in
# _load_all_bundled_plugins() (ctypes.CDLL, no try/except). Repoint the four
# plugins at the flat library. Must be redone after every mujoco reinstall.
MUJOCO_DIR="$ROOT/microduck_rl/.venv/lib/python3.12/site-packages/mujoco"
if [ -d "$MUJOCO_DIR/plugin" ]; then
  for p in "$MUJOCO_DIR"/plugin/*.dylib; do
    [ -e "$p" ] || continue
    install_name_tool -change \
      '@rpath/mujoco.framework/Versions/A/libmujoco.3.10.0.dylib' \
      '@loader_path/../libmujoco.3.10.0.dylib' "$p" 2>/dev/null \
      && echo "  patched $(basename "$p")"
  done
else
  echo "  (no plugin dir at $MUJOCO_DIR -- skipping)"
fi

say "3. HF assets"
uv run --no-sync python "$WORKSPACE/setup/fetch_hf_assets.py" --out "$ROOT/data/hf" || \
  echo "  (asset download failed -- rerun this step later)"

say "4. self-check"
ONNX="$ROOT/data/hf/microduck-policies/alpha_walking.onnx"
uv run --no-sync python -I "$WORKSPACE/setup/check_env_mac.py" --onnx "$ONNX"

cat <<'EOF'

Done. Everyday commands (from ~/100-Vibe/microduck/microduck_rl):

  export CUDA_VISIBLE_DEVICES=""     # mjlab 1.3.0 -> device="cpu"

  uv run list-envs                   # list the trainable tasks
  uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max_iterations 5   # smoke test
  uv run scripts/export.py <TASK_ID> --wandb-run-path <...>                  # -> ONNX
  uv run --with pytest pytest tests/ -q                                      # regression suite

EOF
