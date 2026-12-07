# 在 macOS（Apple Silicon）上继续 MicroDuck 的动作训练

Windows 那套是围绕 **NVIDIA RTX 50 系 + CUDA** 搭的，Mac 上没有 CUDA。本文说清楚三件事：
**哪些能原样搬过来、哪些只能降级跑、以及最实际的分工应该怎么切。**

> 实测环境：macOS 26（Darwin 27.3）/ Apple M3 Pro / 18 GB / arm64 / Python 3.12 / uv 0.11.23
> 测试日期：2026-12-01

---

## 一、一句话结论

**能迁，而且迁过去的东西比想象中多。**

创作链路（人体动作重定向 → 动作库 → 任务注册 → 回归测试 → ONNX 导出 → 部署演练）
**100% 可迁** —— 它是纯 Python + numpy/scipy/mujoco，跟 GPU 一点关系都没有，
而且本机实测**全部通过**（含 393 个回归测试和 ONNX 的 `[1,61] → [1,14]` 契约）。

**训练**能在 Mac 上跑，但只能走 MuJoCo Warp 的 **CPU 后端**（Warp 官方 macOS wheel
根本不含 Metal，二进制里 Metal 符号数为 0）。实测**完全线性于 env 数**：
动作跟踪任务 64 envs = 10.24 s/迭代，所以 **256 envs × 1000 iters ≈ 9.6 小时（过夜能跑）**，
**4096 envs 要 6.4 天（没戏）**。同一份配方在那块 5080 上是 1–2 小时。

**所以：Mac 当"创作台 + 小规模验证 + 过夜跑简单动作"，大训练放 GPU 机。**

---

## 二、分层：什么在 Mac 上是什么待遇

| 层 | Mac 上 | 依据 |
|---|---|---|
| 人体动作重定向工具链（`tools/` 和 `scripts/retarget/`） | ✅ 完全可用 | 实测：三个测试 **ALL CHECKS PASSED**（躯干 ≤1.2°、头部 0.001°、高度 0.015 mm、脚步交替、Froude 时间缩放、BVH 正向运动学） |
| 动作库构建（CMU / LAFAN1 / SOMA / BVH） | ✅ 完全可用 | 只依赖 numpy / scipy / mujoco |
| 任务注册、`list-envs` | ✅ 可用 | mjlab 1.3.0 自己就把 `darwin/arm64` 列进 `required-environments` |
| 回归测试（`pytest tests/`） | ✅ 可用 | **实测 393 passed, 1 skipped, 0 failed**（跳过的是 `test_aarch64_cuda_torch.py`，"not a linux-aarch64 machine with a GPU"）；上游 AGENTS.md 明确写 "CPU, no GPU needed" |
| ONNX 导出（`scripts/export.py`） | ✅ 可用 | torch CPU/MPS + onnxruntime |
| 部署演练（`scripts/infer_policy.py`） | ✅ **比 Windows 更好** | 它用 `termios`/`tty` 做裸模式键盘控制 —— POSIX 模块，Windows 上直接 import 失败，**Mac 上正常** |
| 仿真（MuJoCo Warp） | ✅ 能跑 | 实测：全部 kernel 模块在 CPU 后端编译成功，`mjwarp.step()` 通过；真实 MicroDuck MJCF 站立接触下实测 **12,800 physics steps/s** |
| PPO 训练 | ⚠️ CPU 后端，可过夜跑（降 env 数） | 实测：走路任务 512 envs = **17.0 s/iter**；动作跟踪任务 64 envs = **10.24 s/iter**。完全线性 → 256 envs × 1000 iters ≈ 9.6 h |
| 官方策略 / 训练包下载 + SHA256 校验 | ✅ 可用 | HuggingFace 直连很快（0.8 s）；本机 10 个策略 + 9 个训练包，**SHA256 全部匹配** |
| CUDA 训练 | ❌ 不可能 | Mac 没有 NVIDIA GPU |
| Metal GPU 训练 | ❌ 目前不推荐 | 比 CPU 慢 21–32 倍，且域随机化没做到按 world 随机 |

> **HF 匿名 API 会限流**：反复跑 `fetch_hf_assets.py` 会撞到
> `429 Too Many Requests: you have reached your 'api' rate limit`。
> 设一个 `HF_TOKEN`（免费账号即可）能绕开；已经下到本地的文件不会重下，
> 脚本会直接复用并继续做 SHA256 校验。

---

## 三、装环境：五个坑

上游 `microduck_rl` 的 `uv.lock` **本身就覆盖 macOS**（77 条 `macosx` 记录），
torch 在 darwin 上解析到 PyPI —— 这正是上游想要的（macOS 没有 CUDA wheel）。
所以**不需要 Windows 那套 torch 索引路由**，fork 的 `develop` 分支可以直接用。

真正会卡住的是网络，不是平台：

### 坑 1：`better-actuator-models` 是 git 依赖，代理会掐断 HTTP/2

`pyproject.toml` 里 `better-actuator-models = { git = "https://github.com/Rhoban/bam.git" }`。
在国内代理上拉这个仓库会撞上：

```
error: RPC failed; curl 92 HTTP/2 stream 5 was not closed cleanly: CANCEL (err 8)
error: 5702 bytes of body are still expected
fatal: early EOF
```

**修法：把 git 传输钉在 HTTP/1.1。** 加进 shell 配置或每次带上：

```bash
git config --global http.version HTTP/1.1
```

uv 拉 git 依赖时走的是系统 git，所以这一条全局设置直接生效。

> **本机用的变通（已生效，需要知道它存在）**：代理把这条 HTTP/2 连接掐断后重试仍不稳定，
> 所以在 `~/100-Vibe/microduck/.deps/bam` 放了一份**只含锁定 commit `62bd8ce1` 的本地镜像**，
> 并加了一条 git 重定向：
>
> ```bash
> git config --global url."file:///Users/argo/100-Vibe/microduck/.deps/bam".insteadOf \
>            "https://github.com/Rhoban/bam.git"
> ```
>
> 效果：uv 拉 `better-actuator-models` 时走本地，不再经过代理。
> **撤销**：删掉上面那条 `url.*.insteadOf` 即可（`git config --global --unset ...`）。
> 注意它会把这个仓库的所有 fetch 都指向本地镜像 —— 如果以后要拉 bam 的其它分支，
> 先撤销这条。

> **另一个坑**：锁文件钉的是 commit `62bd8ce1…`，而 `mjlab_frictionloss` 分支头
> 已经走到 `57d13ead…` 了。`git clone --depth 1 --branch mjlab_frictionloss`
> **拿不到**锁里那个 commit —— 会静默装到比锁定版本更新的代码上。要么别用浅克隆，
> 要么 `git fetch --depth 1 origin 62bd8ce12154340be97e06f7f41a0ca8f116d967`。

### 坑 2：uv 的 30 秒 HTTP 超时不够

拉 wheel 时会随机挂在解压阶段：

```
× Failed to download `setuptools==80.9.0`
├─▶ Failed to extract archive: setuptools-80.9.0-py3-none-any.whl
╰─▶ Failed to download distribution due to network timeout.
    Try increasing UV_HTTP_TIMEOUT (current value: 30s).
```

**修法：**

```bash
export UV_HTTP_TIMEOUT=600
export UV_HTTP_RETRIES=10
```

### 坑 2b：PyPI 直连太慢 —— 用镜像装，但别动 lock

本机实测（同一个 index 页面）：

| 源 | 速度 |
|---|---:|
| `pypi.org` | 42 KB/s |
| `pypi.tuna.tsinghua.edu.cn` | 410 KB/s |
| **`mirrors.aliyun.com/pypi`** | **1.55 MB/s** |

直接 `uv sync` 会把锁文件里的 URL 重新解析成镜像，**改掉 `uv.lock`** ——
上游 AGENTS.md 明确说"一次干净的 `uv sync` 是基准线"，lock 被改了 HF Jobs 就跑不动了。

**正确姿势：`uv export` + `uv pip install`（后者不碰 lock）**

```bash
cd ~/100-Vibe/microduck/microduck_rl

# 1) 从 lock 导出当前平台的精确版本（带哈希）
uv export --frozen --no-dev --no-emit-project --format requirements.txt -o /tmp/md-req.txt

# 2) 从镜像装进 venv（uv pip install 不写 uv.lock）
uv pip install --index-url https://mirrors.aliyun.com/pypi/simple \
               --extra-index-url https://pypi.org/simple \
               -r /tmp/md-req.txt

# 3) 本地包和开发依赖
uv pip install -e . --no-deps
uv pip install pytest
```

> ⚠️ **别把镜像写进 `pyproject.toml` 或 `uv.lock`** —— 那会让 HF Jobs 和
> 别人 clone 你的仓库时依赖一个国内镜像。镜像只属于本地环境。

**诊断技巧：`--offline` 立刻告诉你缺哪个包。** 装了半截之后想知道还差什么：

```bash
uv pip install --offline -r /tmp/md-req.txt
```

它会从缓存里解析，只报**真正缺缓存**的那几个（本机实测：125 个包里只缺 `torch`）。
把缺的那个 wheel 从镜像直接抓下来装进 venv：

```bash
# 精确文件名和哈希路径都能从 uv.lock 里挖出来
grep -o 'https://files.pythonhosted.org/packages/[^"]*torch-2\.9\.1[^"]*' uv.lock | sort -u
# -> .../6e/ab/07739fd.../torch-2.9.1-cp312-none-macosx_11_0_arm64.whl

curl -fL -o torch.whl \
  "https://mirrors.aliyun.com/pypi/web/packages/6e/ab/07739fd.../torch-2.9.1-cp312-none-macosx_11_0_arm64.whl"

uv pip install torch.whl
```

> ⚠️ macOS 上 torch 的 wheel 名是 **`cp312-none`** 不是 `cp312-cp312`（和 Linux 不一样），
> 手拼 URL 时容易搞错 —— 从 `uv.lock` 里挖最保险。

### 坑 4：mujoco 3.10.0 的 macOS wheel 插件路径是坏的

装完 `import mujoco` 直接炸：

```
dlopen(.../site-packages/mujoco/plugin/libelasticity.dylib, 0x0006):
  Library not loaded: @rpath/mujoco.framework/Versions/A/libmujoco.3.10.0.dylib
```

**原因**：mujoco 3.10.0 的 macOS wheel 里，插件指向
`@rpath/mujoco.framework/Versions/A/libmujoco.3.10.0.dylib`，
但 wheel 实际只平铺了 `mujoco/libmujoco.3.10.0.dylib` —— **没有 `mujoco.framework/` 目录**。
而 mujoco 的 `__init__.py` 里 `_load_all_bundled_plugins()` 是 `ctypes.CDLL()` **无 try/except**，
所以一个跟 MicroDuck 毫无关系的弹性插件就能把整个 import 打挂。

**修法：把插件的依赖改指向平铺的那个 dylib。**

```bash
SP=.venv/lib/python3.12/site-packages/mujoco
for p in $SP/plugin/*.dylib; do
  install_name_tool -change \
    '@rpath/mujoco.framework/Versions/A/libmujoco.3.10.0.dylib' \
    '@loader_path/../libmujoco.3.10.0.dylib' "$p"
done
```

> `@rpath` 只认 LC_RPATH，不认 `DYLD_LIBRARY_PATH` —— 所以**必须改 dylib 本身**，
> 加环境变量没用。这 4 个插件（elasticity / actuator / sdf / sensor）MicroDuck 一个都不用，
> 但 import 时会被全部加载。
>
> **每次重装 mujoco 都要重跑这条。** `bootstrap.sh` 里已经带上了。

### 坑 5：忘了切 CPU 模式

mjlab 1.3.0 的 `scripts/train.py` 是靠环境变量选设备的：

```python
cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if cuda_visible == "":
    device = "cpu"          # ← Mac 走这条
else:
    device = f"cuda:{local_rank}"
```

**所以每次训练前必须：**

```bash
export CUDA_VISIBLE_DEVICES=""
```

忘了的话会走到 `torch.cuda.device_count() == 0`，然后在 `mjlab/utils/gpu.py:70`
抛 `IndexError: list index out of range` —— 和 Windows 上那个坑是同一个。

---

## 四、训练速度：Mac 能不能训

先看硬约束：

- **Warp 官方 macOS wheel 不含 Metal。** 实测 `libwarp.dylib` 里 Metal 符号数为 **0**，
  `wp.get_devices()` 只有 `cpu`。想要 Metal 得用第三方 fork（见第五节）。
- MuJoCo Warp 在 CPU 后端**能跑**：实测 smooth / broadphase / narrowphase /
  constraint / solver / forward 全部模块编译成功，`mjwarp.step()` 正常。

### 本机实测（M3 Pro，MuJoCo Warp CPU 后端）

`setup/bench_physics.py` 用**真实的 MicroDuck MJCF**（`scene.xml`，groundcontact 模型）
跑 MuJoCo Warp 的 CPU 后端，测物理吞吐。机器人从 **STAND 关键帧**起步（脚踩地、
接触激活）——这一步很关键：默认姿态下机器人悬空，narrowphase/solver 便宜得多，
测出来的数字会乐观 2.6 倍。

| 并行世界数 | 每 step 墙钟 | physics steps/s | env steps/s |
|---:|---:|---:|---:|
| 64 | 7.4 ms | 8,681 | 2,170 |
| 256 | 21.8 ms | 11,736 | 2,934 |
| 1024 | 79.5 ms | **12,887** | 3,222 |
| 4096（外推） | ~319 ms | ~12,800 | ~3,200 |

**总 world-steps/s 是固定的**（Warp 的 CPU 后端是**单线程**的，一次 launch 一个线程
跑完整个数组），不随世界数增加 —— 64 个世界时每步有 ~5 ms 的固定开销摊在 64 个
世界上，4096 个世界时同样每步要 319 ms，只是效率高得多。

**实用结论：envs 越多越划算**（固定开销被摊薄，总吞吐恒定），
但**一次迭代的墙钟时间随 env 数线性增长**。

```
4096 envs 的一次 PPO 迭代 = 4096 × 24 env-steps × 4 substeps ÷ 12800 ≈ 30.7 秒（纯物理）
```

### 完整训练循环的实测（这才是真正要用的数）

物理只是其中一部分。加上 BAM 电压控制律、域随机化、观测/奖励计算和 PPO 网络之后：

| 任务 | envs | 每次迭代 | 每 env 每迭代 |
|---|---:|---:|---:|
| `Mjlab-Velocity-Flat-MicroDuck` | 64 | 2.59 s | 40.5 ms |
| `Mjlab-Velocity-Flat-MicroDuck` | 512 | **17.0 s** | 33.2 ms |
| `Mjlab-Velocity-Flat-MicroDuck` | 4096 | **154 s**（实测 155.3 / 153.2 / 154.0 / 151.8，整轮退出码 0） | 37.6 ms |
| `Mjlab-Expressive-Cmu43T01Walk-MicroDuck` | 64 | **10.24 s** | 160 ms |

**完全线性**，固定开销可以忽略。所以：**降低 env 数是唯一有效的提速手段**，
而代价是 PPO 的 batch 变小（`num_envs × 24`）。

按 CMU 动作任务（每 env 每迭代 ~160 ms）算 1000 iters 的时长：

| envs | 每次迭代 | 1000 iters | 评价 |
|---:|---:|---:|---|
| 4096 | ~11 min | **6.4 天** | ❌ 别想 |
| 1024 | ~2.7 min | 1.5 天 | ❌ |
| 512 | ~82 s | 23 h | ⚠️ 勉强过夜 |
| **256** | **~41 s** | **9.6 h** | ✅ **推荐：过夜跑** |
| 128 | ~20 s | 5.7 h | ✅ 更快的验证 |

对照 RTX 5080：4096 envs / 7000 iters 约 **1–2 小时**。

### 社区里的另一个参照

社区里有一个**专门做 Mac 的 MicroDuck 分支**：
[`keeeeenw/microduck_rl_mac`](https://github.com/keeeeenw/microduck_rl_mac)。
它和本项目的依赖版本**完全一致**（mjlab 1.3.0 / warp 1.12.0 / torch 2.9.1），
额外加了一个 `mac-gpu` extra 和一整个 `src/mjlab_microduck/native_gpu/` 模块，
架构是 **CPU MuJoCo 物理 + Torch MPS 跑 PPO**（不是上游 `uv run train`）。

它在 **M1 Max / 32 GB** 上跑出来的数字：

| 模式 | 每 update 秒数 | transitions/s | 峰值 RSS |
|---|---:|---:|---:|
| MJX/Metal 物理 + MPS 学习 | 174.46 | 8.80 | — |
| **CPU MuJoCo 物理 + MPS 学习**（64 envs） | **5.45** | **282** | — |
| CPU MuJoCo 物理 + MPS 学习（2048 envs） | 40.86 | **1,203** | 7.32 GiB |
| CPU MuJoCo 物理 + MPS 学习（4096 envs） | 109.60 | 897 | 12.36 GiB |

它实际训成过走路：4096 envs × 6000 updates = **589,824,000 次环境转移**，
导出的 ONNX 在模拟器里 52 次试验（20 分钟）全部没摔。

> 注意两条路的物理后端不同：它用 **MuJoCo C**（`mujoco` 库）逐个世界跑，
> 本机测的是 **MuJoCo Warp 的 CPU 后端**（批量）。本机 M3 Pro 的数字更好，
> 但 M3 Pro 只有 18 GB 内存 —— 4096 envs 在那台 M1 Max 上峰值 RSS 是 12.36 GiB，
> 这边要留意换页。

### 建议的分工

```
Mac（M3 Pro）                       GPU 机（Windows 5080 / HF Jobs / 租卡）
─────────────────────────────       ──────────────────────────────
动作重定向  ←→  动作库 CSV           训练  ←  动作库 CSV
奖励函数改动                          冒烟测试 / 正式训练
cfg 测试（pytest）                    ONNX 导出
ONNX 导出 + 部署演练                 视频回放
小规模冒烟测试（64 envs / 5 iters）
过夜跑简单动作（256 envs / 1000 iters ≈ 10 h）
```

两边共用同一个 `motion_data/` 目录（git 同步或直接拷贝），
CSV 是纯文本，**格式完全一致**，不存在兼容问题。

> 云端备选：上游自带 `--hf-jobs`（Hugging Face Jobs，L4 约 $0.8/小时），
> `pyproject.toml` 和 lock 都不用改，是最省事的"远端 GPU"。
>
> **该放 GPU 的是**：4096 envs 的正式训练（Mac 上要 6.4 天）、
> 步态和重度 curriculum 的恢复任务（4000–6000 iters）。

---

## 五、Metal 路线：现在还不该用

Apple Silicon 上有两个社区方案能让 MuJoCo Warp 跑在 Metal 上：

| 方案 | 状态 |
|---|---|
| [`keeeeenw/mjlab-mac-metal`](https://github.com/keeeeenw/mjlab-mac-metal) + `mujoco-mac-metal` | mjlab 的 Apple Metal 分支，加了 `MetalSimulation`，支持 `--device mps` 端到端 PPO |
| [`innate-inc/warp-metal`](https://github.com/innate-inc/warp-metal) | 给 Warp 加 `metal:0` 设备的 fork |

**但它们目前都不适合 MicroDuck 训练，理由是作者自己给的实测数据：**

```
Cartpole-Swingup PPO iter (1024 envs)    CPU 270.3 ms   |   Metal 5,743.8 ms
```

**Metal 比 CPU 慢 21 倍。** 原因是实现优先保证和 C `float64` 的数值等价
（补偿精度平面 + 每步回滚账本），还没有做吞吐优化；
另外还有两个硬伤：

1. **域随机化没做到按 world 随机**（`MetalSimulation` 里 `geom_friction`/`body_mass`
   是所有 world 共享的）。MicroDuck 的训练重度依赖 DR，这一条**直接是正确性问题**，
   不是性能问题。
2. **O(nr²) 调试工作区**，导致 ~600 个 geom 的 Rough 地形任务放不进 `int32` 索引。

`microduck_rl_mac` 那边的对照更狠：**Metal 物理比 CPU 物理慢 32 倍**。

加上 mjlab 版本错位（Metal 分支基于 mjlab 1.5.3 + MuJoCo 3.10.0，
而 fork 钉的是 mjlab 1.3.0），现在切过去要改的东西不少。

**结论：先别碰。** 等它把吞吐优化做完、DR 改成按 world 随机，再评估。

### 如果确实要在 Mac 上训：走 `microduck_rl_mac` 那条路

它的 CPU MuJoCo 物理 + MPS PPO 是目前唯一有**实测训成走路**记录的 Mac 路线。

**代价：它是表达性动作工作之前的分支** —— 里面**没有** CMU / expressive 那批任务，
只有它自己验证过的 flat velocity 任务。要用它训 CMU 动作，
需要把 `expressive_motions.py`、`microduck_expressive_env_cfg.py`、
`motion_data/` 那一套搬过去 —— 依赖版本一致、目录结构一致，属于**中等量的移植**，
不是重写。

### 更好的折中：只把物理留在 Mac，网络留在 GPU

`native_gpu` 那套的思路其实可以拆开用：**物理在 Mac 的 CPU 上跑、PPO 网络放 GPU 上跑**，
中间通过某种 IPC/共享内存同步。但在 macOS 上没有 CUDA，Mac 也当不了远程 GPU 节点，
所以这条路走不通 —— **GPU 那端必须是另一台机器**。

---

## 六、命令速查

```bash
cd ~/100-Vibe/microduck/microduck_rl
export CUDA_VISIBLE_DEVICES=""      # ← 必须
export WANDB_MODE=disabled          # ← 本机没登录 wandb 时加这个（否则报 "No API key configured"）

uv run list-envs                                    # 列出所有可训练任务
uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max_iterations 5   # 冒烟测试
uv run train <TASK_ID> --env.scene.num-envs 4096                        # 正式训练（CPU 模式会慢）
uv run --with pytest pytest tests/ -q                                  # 回归测试
uv run scripts/export.py <TASK_ID> --wandb-run-path <...>                # 导出 ONNX
uv run scripts/infer_policy.py --walking <policy.onnx>                   # 部署演练（键盘可驾驶）
```

> ⚠️ **跑 pytest 一定要用 `uv run`（或把 `.venv/bin` 加进 PATH）。**
> `tests/test_hf_jobs_flag.py::test_train_on_path_is_a_mjlab_trainer` 用
> `shutil.which("train")` 找脚本；直接 `.venv/bin/python -m pytest` 时
> venv 的 `bin` 不在 PATH 上，会假报 "no `train` on PATH"。
>
> 本机实测：**393 passed, 1 skipped, 0 failed**（11.5 秒）。
> 跳过的那一个是 `test_aarch64_cuda_torch.py` —— "not a linux-aarch64 machine with a GPU"。

> **wandb**：训练默认写 wandb（project `mjlab_microduck`）。本机没 `wandb login` 的话，
> 用 `WANDB_MODE=disabled` 关掉，日志仍会落在 `logs/<experiment_name>/`；
> 要看曲线就装 `tensorboard` 或在 GPU 那边登录 wandb 再导出。

自检：

```bash
uv run --no-sync python -I ../microduck-rl-windows/setup/check_env_mac.py \
    --onnx ../data/hf/microduck-policies/alpha_walking.onnx
```

---

## 七、接着做的具体落点

fork 里 **14 个 CMU 动作已经重定向完、也注册成任务了，但一个都还没训**。

| 项 | 值 |
|---|---|
| 动作库 | `src/mjlab_microduck/tasks/motion_data/` 里 22 个 CSV（14 个 CMU + SOMA + demo + tremendous） |
| 待训任务 | `Mjlab-Expressive-Cmu05T01Walk-MicroDuck` 这种命名，每个动作两个 profile：base 和 `-Feet`（脚步加权 ×2） |
| 数量 | 14 × 2 = **28 个任务** |
| 上游预算 | 简单一次性把戏 ≈ 1000 iters @ 4096 envs |
| **本机实测（冒烟测试）** | `Mjlab-Expressive-Cmu43T01Walk-MicroDuck` 64 envs / 5 iters → **退出码 0**，iteration time **10.24 s**，`nan_state = 0`，所有惩罚项 ≤ 0 |
| 本机可行配置 | **256 envs × 1000 iters ≈ 9.6 小时**（过夜）；4096 envs 要 6.4 天，别想 |

> 注意：动作跟踪任务比走路任务**贵 ~4 倍**（64 envs 下 10.24 s/iter vs 2.59 s/iter）——
> reward 项多得多（track_head / step_foot_track / step_contact / step_clearance …），
> 外加每步要插值运动参考。规划训练时长时按这个倍数算。

**推荐顺序：**

1. **先在 Mac 上跑通一个**（已经验证过，命令如下）：
   ```bash
   cd ~/100-Vibe/microduck/microduck_rl
   export CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled
   uv run --no-sync train Mjlab-Expressive-Cmu43T01Walk-MicroDuck \
       --env.scene.num-envs 64 --agent.max_iterations 5
   ```
   退出码 0、没有 NaN、每个 `Episode_Reward/<penalty>` ≤ 0 → 说明这条动作在 Mac 上是通的。
2. **过夜跑正式训练，用 256 envs**（不是 4096）：
   ```bash
   uv run --no-sync train Mjlab-Expressive-Cmu43T01Walk-MicroDuck --env.scene.num-envs 256
   ```
   约 41 s/迭代 × 1000 iters ≈ 9.6 小时。**batch 会比上游的 4096 小 16 倍**，
   学得慢一些，但足够看出"这个动作能不能训出来"。
   内存无忧（256 envs 峰值不到 2 GiB）。
3. **真正的 4096-env 训练放 GPU 机**（Windows 那台 5080，或上游的 `--hf-jobs`）。
   两边用**同一个任务 ID、同一份 motion_data CSV**，只有物理后端不同，
   出来的策略可以互相比较。
4. **导出 ONNX 并在真机上热切换**：
   ```bash
   uv run --no-sync scripts/export.py Mjlab-Expressive-Cmu43T01Walk-MicroDuck --wandb-run-path <...>
   ```
   （训练时 mjlab 会自动导出一份到 `logs/<experiment>/<run>/*.onnx`，
   本机实测形状是 `[1,61] -> [1,14]`，符合部署契约。）

> ⚠️ **注意 reward 的符号约定**（`docs/训练避坑清单.md` 第二节）：
> mjlab 自带 cost 函数返回 ≥ 0 → 权重取负；microduck 自己写的 `*_penalty` 返回 ≤ 0 → 权重取正。
> 搞反了策略会专门去刷分。**万能检查：wandb 里每个 `Episode_Reward/<penalty>` 必须 ≤ 0。**

---

## 八、和 Windows 那份文档的关系

`docs/Windows训练环境.md` 讲的是**把 Linux-only 的东西补成 Windows 可用**
（torch 的 cu128 索引路由、CUDA graph 在 WDDM 上的坑、`termios` 不可用、编码问题）。

这份文档讲的是**macOS 上能迁什么、不能迁什么**。

**两份不冲突，是同一个项目的两端**：
Windows 那边有 GPU、训练快；Mac 这边是创作台、工具链完整、部署演练可用。
`tools/` 里的重定向代码两边共用 —— 它本来就是纯 Python 的。
