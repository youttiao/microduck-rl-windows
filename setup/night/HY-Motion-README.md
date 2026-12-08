# HY-Motion 1.0 在本机的部署

腾讯混元 `HY-Motion-1.0`：文本 → 3D 人体骨骼动作（SMPL-H 骨架，30 FPS）。
仓库 `Tencent-Hunyuan/HY-Motion-1.0`，权重 `tencent/HY-Motion-1.0`。

结论：**能在本机跑起来**。上游说需要 24~26 GB 显存，那是**没做量化**的数字；
把文本编码器 Qwen3-8B 量化掉之后，本机（RTX 5080 Laptop，16 GB）实测峰值
**9.18 GB**，跑满速。

---

## 1. 为什么上游要 26 GB

显存的大头不是动作模型，而是**文本编码器**：

| 组件 | 参数 | bf16 权重 |
|---|---|---|
| 动作 DiT（Lite） | 0.46B | 1.8 GB |
| 动作 DiT（完整版） | 1.0B | 4.2 GB |
| **文本编码器 Qwen3-8B** | 8B | **16.4 GB** |
| 句向量编码器 CLIP-L | 0.43B | 1.7 GB |

DiT 的 cross-attention 吃的是 Qwen3-8B 最后一层 hidden state（4096 维），
所以这个 LLM 是**推理主路径**的一部分，不能简单砍掉——只能量化。

## 2. 量化方案（本仓库自己实现的，没用 bitsandbytes）

`hymotion/network/text_encoders/quant_llm.py`：纯 PyTorch 的 weight-only 量化。

- **int4**（group=64，对称量化）：LLM 从 16.4 GB → **3.1 GB**
- **int8**（per-output-channel）：LLM → 8.5 GB
- 激活和计算都保持 bf16，和 bitsandbytes 的 NF4/int8 是同一套路
- 权重按 safetensors 分片加载、加载一片量化一片再释放，内存峰值是
  "一个分片 + 量化后的模型"，不是 bf16 原版的 16 GB 全量驻留
- `lm_head` 直接摘掉（只要 hidden states，不做自回归生成），省 1.2 GB

不用 bitsandbytes 的原因：它要装一个往 torch 里插 CUDA kernel 的原生扩展，
这台 Windows 机器上装不上。自实现的版本不依赖任何原生扩展。

## 3. 目录布局

```
D:\duck\src\HY-Motion-1.0\        代码 (上游 clone + 本地改动)
D:\duck\models\hymotion\ckpts\    权重 (19.5 GB)
    Qwen3-8B\                      文本编码器, 16.4 GB
    clip-vit-large-patch14\        句向量编码器, 1.7 GB
    tencent\HY-Motion-1.0-Lite\    动作模型 (config.yml + latest.ckpt), 1.8 GB
D:\duck\venvs\hymotion\            独立 venv (torch 2.9.1+cu128)
D:\duck\setup\hymotion.ps1         封装脚本
D:\duck\runs\hymotion\             生成结果
```

权重和代码分开：权重下载自 ModelScope（国内 42 MB/s，比 HF 快 100 倍）。

## 4. 依赖上的坑（上游 requirements.txt 直接用不了）

| 上游 pin | 问题 | 这里的做法 |
|---|---|---|
| `torch==2.5.1` | 没有 sm_120 内核，RTX 50 系上直接报 "no kernel image" | `torch 2.9.1+cu128`（和 microduck_rl 同一套，已验证） |
| `flash_attn` | Windows 上要 nvcc 现场编译 | 不用：代码里所有注意力都是 `mode="torch"`，走 `F.scaled_dot_product_attention` |
| `fbxsdkpy` | 需要 FBX SDK 原生库 | 不用：`import fbx` 是 try/except，缺了只是没有 FBX 导出 |
| `diffusers` / `omegaconf` / `click` | 推理路径根本不 import | 去掉 |
| Windows 的 PyPI torch | PyPI 上的 Windows torch wheel 是 **CPU-only** | 必须走 `https://download.pytorch.org/whl/cu128`（或阿里云镜像） |

完整清单见 `D:\duck\src\HY-Motion-1.0\requirements-win.txt`。

## 5. 怎么用

```powershell
# 环境自检
D:\duck\setup\hymotion.ps1 verify

# 批量文生动作 (提示词目录里放 .txt, 每行 "文本#帧数")
D:\duck\setup\hymotion.ps1 infer -Prompts D:\duck\runs\hymotion\prompts

# int8 / 完整版模型
D:\duck\setup\hymotion.ps1 infer -Bits 8 -Model full

# 网页界面
D:\duck\setup\hymotion.ps1 serve
```

原始命令（不经过封装）：

```powershell
$env:HY_MOTION_LLM_QUANT="int4"
$env:HY_MOTION_QWEN_PATH="D:/duck/models/hymotion/ckpts/Qwen3-8B"
$env:HY_MOTION_CLIP_PATH="D:/duck/models/hymotion/ckpts/clip-vit-large-patch14"
cd D:\duck\src\HY-Motion-1.0
D:\duck\venvs\hymotion\Scripts\python.exe local_infer.py `
  --model_path D:\duck\models\hymotion\ckpts\tencent\HY-Motion-1.0-Lite `
  --input_text_dir D:\duck\runs\hymotion\prompts `
  --disable_rewrite --disable_duration_est --num_seeds 1 `
  --output_dir D:\duck\runs\hymotion\int4
```

环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `HY_MOTION_LLM_QUANT` | `int4` | `int4` / `int8` / `bf16`(不量化) / `cpu`(LLM 放内存) |
| `HY_MOTION_LLM_DEVICE` | `cuda:0` | 量化 LLM 的加载设备 |
| `HY_MOTION_LLM_GROUP_SIZE` | 64 | int4 的分组大小 |
| `HY_MOTION_CLIP_DTYPE` | `bf16` | CLIP 精度，`fp32` 可对齐上游 |
| `HY_MOTION_QWEN_PATH` / `HY_MOTION_CLIP_PATH` | 仓库下 `ckpts/` | 权重位置 |

## 6. 输出格式

每个提示词一组文件（`<序号>_000.npz`）：

| key | shape | 含义 |
|---|---|---|
| `poses` | (F, 156) | 52 关节 axis-angle，SMPL-H |
| `trans` | (F, 3) | 根节点平移 |
| `Rh` | (F, 3) | 根节点旋转 (axis-angle) |
| `betas` | (1, 16) | 体型 |

帧率 30 FPS。长度 = 提示词里 `#帧数`（不给就是 100 帧 ≈ 3.3 s）。

**接 retargeting**：soma-retargeter 那边吃的是 BVH，所以还需要一步
SMPL-H → BVH 的转换（`tools/bvh.py` 那套逻辑反过来写即可：BVH = 层级 +
每帧关节位置，SMPL-H 的关节位置可以从 poses 做 forward kinematics 得到）。

## 7. 改过的上游代码

| 文件 | 改动 |
|---|---|
| `hymotion/network/text_encoders/quant_llm.py` | **新增**，纯 torch 的 int4/int8 weight-only 量化 |
| `hymotion/network/text_encoders/text_encoder.py` | 加量化开关（环境变量）、`move_to_device()`、权重路径可配 |
| `hymotion/pipeline/motion_diffusion.py` | `to()` 里跳过量化 LLM；`encode_text()` 把文本特征搬到 DiT 设备；body model 显式搬设备 |
| `hymotion/pipeline/body_model.py` | body model 路径可配；加了一次性设备打印 |
| `hymotion/utils/visualize_mesh_web.py` | 输出目录在仓库外时不再被 `sanitize_folder_name` 砍掉盘符 |
| `local_infer.py` | 打印 GPU 显存峰值；异常时打印 traceback |

已修的 bug（上游在 Windows 上跑必踩）：
1. CLIP 留在 CPU → `get_module_device` 返回 CPU → input_ids 和 GPU 上的
   embedding 撞设备。量化路径下 CLIP 必须单独搬。
2. body model 的 buffer 没上 GPU → `simple_lbs` 里 advanced indexing 报设备不一致。
3. HTML 预览把绝对路径 sanitize 掉盘符 → 找不到 npz。

## 8. 性能实测（RTX 5080 Laptop, 16 GB）

| 配置 | 峰值显存 | 说明 |
|---|---|---|
| int4 + Lite | **9.18 GB** | 本机默认 |
| int8 + Lite | ~12 GB | 质量更接近原版 |
| int4 + 完整版 | ~11.5 GB | 1.0B DiT |
| 不量化 + Lite | ~24 GB | 超出本机显存 |

模型加载（含 16.4 GB 权重量化）约 2~3 分钟，之后每条 5 秒提示词约 3 秒。
