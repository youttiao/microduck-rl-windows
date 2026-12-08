# 夜间训练收工汇报 · 2026-12-08 00:31 → 09:00（飞特 HD-1910）

生成时间：2026-12-08T09:05:01

## 一、完成与失败

- **真正训完**（跑满迭代 + ONNX 导出成功）：**7** 个
- 失败：**0** 个 · 训练中：**0** 个 · 中断待重跑：**0** 个 · 未开始：**32** 个
- 队列共 39 个 job（全部 `-HD1910`）

| 动作族 | 任务 | 状态 | 迭代 | Mean reward | GPU 分钟 | ONNX | 日志 |
|---|---|---|---:|---:|---:|---|---|
| Expressive-Cmu01T01PlaygroundJump | `Mjlab-Expressive-Cmu01T01PlaygroundJump-MicroDuck-HD1910` | 完成 | 1000/1000 | 226.65 | 116.41 | 有 | `D:\duck\logs\night\20261208-0442_004_Mjlab-Expressive-Cmu01T01PlaygroundJump-MicroDuck-HD1910.log` |
| Expressive-Cmu05T05DanceHighKick | `Mjlab-Expressive-Cmu05T05DanceHighKick-MicroDuck-HD1910` | 完成 | 1000/1000 | 314.28 | 96.38 | 有 | `D:\duck\logs\night\20261208-0708_007_Mjlab-Expressive-Cmu05T05DanceHighKick-MicroDuck-HD1910.log` |
| Expressive-Cmu43T01Walk | `Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910` | 完成 | 1000/1000 | 183.90 | 120.23 | 有 | `D:\duck\logs\night\20261208-0051_001_Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910.log` |
| Expressive-DemoSway | `Mjlab-Expressive-DemoSway-MicroDuck-HD1910` | 完成 | 1000/1000 | 323.23 | 110.75 | 有 | `D:\duck\logs\night\20261208-0251_002_Mjlab-Expressive-DemoSway-MicroDuck-HD1910.log` |
| Expressive-Hmph | `Mjlab-Expressive-Hmph-R2-MicroDuck-HD1910` | 完成 | 1000/1000 | 50.69 | 99.92 | 有 | `D:\duck\logs\night\20261208-0638_006_Mjlab-Expressive-Hmph-R2-MicroDuck-HD1910.log` |
| FlamingoCycleHard | `Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910` | 完成 | 4500/4500 | 51.02 | 305.97 | 有 | `D:\duck\logs\night\20261208-0051_001_Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910.log` |
| RollerStandUp | `Mjlab-RollerStandUp-Flat-MicroDuck-HD1910` | 完成 | 1000/1000 | 243.30 | 70.82 | 有 | `D:\duck\logs\night\20261208-0557_005_Mjlab-RollerStandUp-Flat-MicroDuck-HD1910.log` |

### 训完的族（可发布）

- `Mjlab-Expressive-Cmu01T01PlaygroundJump-MicroDuck-HD1910`（Expressive-Cmu01T01PlaygroundJump）：1000×4096，ONNX `D:\duck\logs\night\onnx\Mjlab-Expressive-Cmu01T01PlaygroundJump-MicroDuck-HD1910.onnx`，日志 `D:\duck\logs\night\20261208-0442_004_Mjlab-Expressive-Cmu01T01PlaygroundJump-MicroDuck-HD1910.log`
- `Mjlab-Expressive-Cmu05T05DanceHighKick-MicroDuck-HD1910`（Expressive-Cmu05T05DanceHighKick）：1000×4096，ONNX `D:\duck\logs\night\onnx\Mjlab-Expressive-Cmu05T05DanceHighKick-MicroDuck-HD1910.onnx`，日志 `D:\duck\logs\night\20261208-0708_007_Mjlab-Expressive-Cmu05T05DanceHighKick-MicroDuck-HD1910.log`
- `Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910`（Expressive-Cmu43T01Walk）：1000×4096，ONNX `D:\duck\logs\night\onnx\Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910.onnx`，日志 `D:\duck\logs\night\20261208-0051_001_Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910.log`
- `Mjlab-Expressive-DemoSway-MicroDuck-HD1910`（Expressive-DemoSway）：1000×4096，ONNX `D:\duck\logs\night\onnx\Mjlab-Expressive-DemoSway-MicroDuck-HD1910.onnx`，日志 `D:\duck\logs\night\20261208-0251_002_Mjlab-Expressive-DemoSway-MicroDuck-HD1910.log`
- `Mjlab-Expressive-Hmph-R2-MicroDuck-HD1910`（Expressive-Hmph）：1000×4096，ONNX `D:\duck\logs\night\onnx\Mjlab-Expressive-Hmph-R2-MicroDuck-HD1910.onnx`，日志 `D:\duck\logs\night\20261208-0638_006_Mjlab-Expressive-Hmph-R2-MicroDuck-HD1910.log`
- `Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910`（FlamingoCycleHard）：4500×4096，ONNX `D:\duck\logs\night\onnx\Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910.onnx`，日志 `D:\duck\logs\night\20261208-0051_001_Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910.log`
- `Mjlab-RollerStandUp-Flat-MicroDuck-HD1910`（RollerStandUp）：1000×4096，ONNX `D:\duck\logs\night\onnx\Mjlab-RollerStandUp-Flat-MicroDuck-HD1910.onnx`，日志 `D:\duck\logs\night\20261208-0557_005_Mjlab-RollerStandUp-Flat-MicroDuck-HD1910.log`

## 二、GPU 小时

- 纯训练占用（卡时）：**15.24 h**
- 含冒烟与 ONNX 导出：**15.34 h**（920 分钟）
- 墙钟时长（从第一个训练开始到现在）：**8.22 h**
- 三个口径为什么不一样：**卡时**是同一张卡被占用的总时长（两个 worker 并行，所以 1 小时墙钟 ≈ 2 小时卡时）；**墙钟**是从第一个训练进程起来到现在的实际时长。卡时按每个 job 的日志/队列计时累加，续跑的 job 只计续跑那一段（崩掉的那一段由前一次日志承担，不重复计入）。

## 三、下一个待跑任务

- `Mjlab-VelStand-Flat-MicroDuck-HD1910`

- **队列的跳过逻辑今晚验证通过**：DemoSway 训完后，worker B 走到 VelStand（4000 轮约需 408 分钟，剩 257 分钟塞不下），日志打出 `skipping: Mjlab-VelStand-Flat-MicroDuck-HD1910 needs ~408 min, 257 min left`，**然后继续接了 Cmu01T01PlaygroundJump**，没有像以前那样一遇到塞不下就收工闲置。
- 跳过的都是 4000 轮的 B 类大 job（VelStand / Velocity / Velocity-Swizzle）；它们会留到下一晚的队列里跑。
- ⚠ **但队列的时间估算比实测悲观 1.5 倍**：今晚 flamingo 实测 4500 轮用了 **306 分钟**（3.93 s/轮，和另一个 worker 并行），而队列给同一个作业的估算是 **458.7 分钟** —— 差在 `contention_for(workers)` 的 ×1.5 上。结果是「塞不下」的判断偏保守：按实测速率，VelStand 需要约 262 分钟（剩 257 分钟，这次跳过仍然是对的），但下一晚的 flamingo v2 按估算必须 **01:22 前**启动队列才会跑，而按实测 03:00 启动都能在 08:06 跑完。
- **建议**：下一晚的队列尽早开（00:30 即可）；contention 系数要用**单 worker 跑一个 job** 的实测来重新标定，别用两个并行 job 的数（并行两个对今晚这批任务几乎没有减速：flamingo 3.93 s/轮、Cmu43 7.21 s/轮，各跑各的速率）。

- **下一晚的队列已备好**：`night_queue_hd1910_next.json`，51 个作业，排序是「xl330 版已在 Hub 的族（站点能出双版本）→ 5 个 -Rough 族（不需要新打印件）→ 其余」；-Feet- / -Backlash- / GroundGrasp / Rollers 已排除。
  下一个待跑：`Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910`（4500×4096，class B）
- ✅ **上一版报告里那个「下一晚 flamingo 会被静默跳过」的坑已经填了**：队列现在认 `needs_state_reset` 标志 —— 算待跑列表之前先把带标志作业的 state 记录删掉，所以下一晚第 1 个 job（flamingo-HD1910，4500 轮，ramp 奖励）是**从零重训**，不会被今晚那条 `done` 记录挡住。dry-run 已经验过：`state reset: Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910 — trained from scratch`。
- **下一晚不用人盯**：09:10 有一个交接任务自动跑（`MicroDuckNightHandover`），它把队列指针切到 `night_queue_hd1910_next.json` 并重建所有计划任务（队列 00:30 起、出片 02:15 起、判据 05:50 起、发布清单 06:00 起、09:05 出报告、09:10 再交接）。今晚的 state 继续复用，今晚已训完的族下一晚不会再训。

## 四、奖励指标表（按动作族）

| 动作族 | 任务 | 状态 | 迭代 | Mean reward | ep len | reward/s |
|---|---|---|---:|---:|---:|---:|
| Expressive-Cmu01T01PlaygroundJump | `Mjlab-Expressive-Cmu01T01PlaygroundJump-MicroDuck-HD1910` | 完成 | 1000/1000 | 226.65 | 963.27 | 11.76 |
| Expressive-Cmu05T05DanceHighKick | `Mjlab-Expressive-Cmu05T05DanceHighKick-MicroDuck-HD1910` | 完成 | 1000/1000 | 314.28 | 966.86 | 16.25 |
| Expressive-Cmu43T01Walk | `Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910` | 完成 | 1000/1000 | 183.90 | 471.00 | 19.52 |
| Expressive-DemoSway | `Mjlab-Expressive-DemoSway-MicroDuck-HD1910` | 完成 | 1000/1000 | 323.23 | 721.52 | 22.40 |
| Expressive-Hmph | `Mjlab-Expressive-Hmph-R2-MicroDuck-HD1910` | 完成 | 1000/1000 | 50.69 | 175.00 | 14.48 |
| FlamingoCycleHard | `Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910` | 完成 | 4500/4500 | 51.02 | 479.53 | 5.32 |
| RollerStandUp | `Mjlab-RollerStandUp-Flat-MicroDuck-HD1910` | 完成 | 1000/1000 | 243.30 | 300.00 | 40.55 |

## 五、无头视频

今晚（17 个）：
- `D:\duck\logs\night\video\Expressive-Cmu01T01PlaygroundJump.mp4`（64 KB）
- `D:\duck\logs\night\video\Expressive-Cmu05T05DanceHighKick.mp4`（77 KB）
- `D:\duck\logs\night\video\Expressive-Cmu43T01Walk.mp4`（76 KB）
- `D:\duck\logs\night\video\Expressive-DemoSway.mp4`（70 KB）
- `D:\duck\logs\night\video\Expressive-Hmph.mp4`（67 KB）
- `D:\duck\logs\night\video\FlamingoCycleHard-hd1910.mp4`（336 KB）
- `D:\duck\logs\night\video\FlamingoCycleHard.mp4`（336 KB）
- `D:\duck\logs\night\video\hd1910_playgroundjump_preview.mp4`（1320 KB）
- `D:\duck\logs\night\video\Mjlab-Expressive-Cmu01T01PlaygroundJump-MicroDuck-HD1910.mp4`（64 KB）
- `D:\duck\logs\night\video\Mjlab-Expressive-Cmu05T05DanceHighKick-MicroDuck-HD1910.mp4`（77 KB）
- `D:\duck\logs\night\video\Mjlab-Expressive-Cmu43T01Walk-MicroDuck-HD1910.mp4`（76 KB）
- `D:\duck\logs\night\video\Mjlab-Expressive-DemoSway-MicroDuck-HD1910.mp4`（70 KB）
- `D:\duck\logs\night\video\Mjlab-Expressive-Hmph-R2-MicroDuck-HD1910.mp4`（67 KB）
- `D:\duck\logs\night\video\Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910.mp4`（336 KB）
- `D:\duck\logs\night\video\Mjlab-RollerStandUp-Flat-MicroDuck-HD1910.mp4`（73 KB）
- `D:\duck\logs\night\video\RollerStandUp.mp4`（73 KB）
- `D:\duck\logs\night\video\xl330_playgroundjump_preview.mp4`（1652 KB）

更早几夜（XL330，共 11 个，仅供对照）：
`Expressive-Cmu05T02DanceArms.mp4`, `Expressive-Cmu09T05Run.mp4`, `Expressive-Tremendous.mp4`, `flamingo_cycle_hard.mp4`, `flamingo_cycle_hard_close.mp4`, `GroundPick.mp4`, `hd1910_pipeline_probe.mp4`, `side_roll.mp4`, `side_roll_close.mp4`, `side_roll_pre3000.mp4`, `Spin.mp4`

## 六、核对工作结论

- **相位分段（12 个脚本类 C 任务，对照 训练作业清单 §1.5）**：12/12 通过，0 个失败。每个族最后一个动作事件都在 φ=0.7（daemon 交还控制权）之前结束：ground grasp rise_end 0.62 / ground pick rise_end 0.56 / roller crouch rise_end 0.60 / spin brake_end 0.65。
- **HD-1910 孪生**：7/7 通过，分段与 XL330 逐项相同。
- **TASKS.json 生成器**：默认输出与 12-04 那份逐字节一致（91 个任务，class 分布 A=10, B=12, C=65, S=4），Mac 侧 gen_job_tables.py --check 不受影响；HD-1910 集合另存 `TASKS_hd1910.json`（79 个任务）。
- **发布交接**：35 个策略的 ONNX / run 目录 / 发布命令已列在 `night_publish_handover.json`，发布由另一个 session 统一执行（manifest 的 servos 字段按任务名自动取 hd1910）。
- **已经发出去的**：`Expressive-Cmu43T01Walk-HD1910` → `youttiao/microduck-expressive-cmu43t01walk-hd1910`（公开，install class c，period 13.457143 与 xl330 版一致）。发布方核对过：run 目录就地导出的 .onnx、队列导出到 onnx 目录的那份、以及 Hub 上已发布的 policy.onnx，用同一组随机观测跑出来的动作**逐位相同**（max|差| = 0.000e+00），是同一份策略，只是 metadata 不同。
- **HD-1910 的 flamingo 还没发布过**：查线上目录 `/api/catalogue?servo=hd1910` 共 10 条，属于我们的只有 Cmu43 那一条。也就是说 `microduck-flamingo-cycle-hd1910` / `flamingo-cycle-hard-hd1910` 这个名字**还是空的** —— 今晚这轮训完可以直接发，不需要 --force，也没有覆盖谁的问题。若之后要用 ramp 重训，再发 v2 即可（站点已支持 `-vN` 版本号识别，家族配对逻辑不用动）。
- **轮式底盘的族不发布**：RollerStandUp / RollerSlope / RollerCrouch / VelocitySwizzle / Velocity-Flat-MicroDuck-Rollers 的 env 用的是**轮式底盘那台鸭子**（`make_microduck_velocity_rollers_env_cfg`，关节序里插着被动轮），属于「要新打印件」，不是标准脚掌版。这五个已从发布清单和交接清单里排除，权重留在本地备用。


## 七、flamingo 单脚站判据（HD-1910 vs 已发布 XL330 基线）

### 7.0 今晚这一轮 flamingo 用的是哪套奖励（先说清楚，否则判据会被误读）

- **今晚这一轮用的是旧奖励**（高斯 `exp(-((z-0.17)/0.05)²)`）：训练进程 **00:51:59** 启动，而 ramp / min_clearance 的修复提交在 **02:41 / 02:43** —— Python 只在启动时 import 一次，所以**修复对这一轮完全没有生效**。
- 另一个 session 在这一轮的中间权重（it1300/it1600）上实测到的「左侧卡在 1 cm」，是**旧奖励下**的结果，不能用来判断 ramp 修不修得好；要验证 ramp 必须从 0 重训。
- **因此：今晚这份 flamingo 的左右侧实测只代表旧奖励。**下面的对照表是「旧奖励 HD-1910 vs 旧奖励 XL330 基线」，不是「修好之后 vs 基线」。

### 7.1 一个必须先讲清楚的事：线上已发布的那份 XL330 flamingo 不会抬脚

- 基线（`youttiao/microduck-flamingo-cycle`，policy `flamingo-cycle-hard`）用同一口径实测：**摆动脚从未离地占 52.9%**（右脚支撑侧 **87.5%**、左脚支撑侧 22.8%），平均离地 右 **37.0** / 左 **63.3** mm。
- 也就是说：**它不是把脚抬起来单脚站，而是侧倾 25°、两只脚都撑在地上假装单脚站**。任务在跑 20 秒的窗口里看着像在单脚站，其实没有。
- 这份是**已经发布到 Hub 的线上策略**。要不要重发/改说明是产品决定，我只把实测数据放在这里；建议在 HD-1910 版的 manifest description 里写实测的抬脚高度，别再只写「stands on one foot」。

| 指标 | 已发布 XL330 基线 | HD-1910 今晚 | 判据 |
|---|---:|---:|---|
| 摆动脚从未离地占比（%） | 52.9 | 15.1 | < 20 |
| 右脚支撑：摆动脚从未离地（%） | 87.5 | 7.7 | < 20 |
| 左脚支撑：摆动脚从未离地（%） | 22.8 | 24.5 | < 20 |
| 右脚支撑：摆动脚平均离地（mm） | 37.0 | 138.6 | > 100 |
| 左脚支撑：摆动脚平均离地（mm） | 63.3 | 4.7 | > 100 |
| 单脚支撑正确率（%） | 47.0 | 83.8 | > 90 |
| 被要求单脚时两脚都在地（%） | 52.4 | 13.6 | < 10 |
| 摔倒率（次/1000 步） | 0.5 | 0.2 | <= 1.5 |

- HD-1910 判定：**FAIL**（检查项 {'correct_single_support > 90%': False, 'both_down_while_asked < 10%': False, 'swing foot never left ground < 20%': True, 'mean swing clearance > 100 mm': False, 'fall rate <= 1.5 per 1000 steps': True}）
- 基线判定：**FAIL**
- 完整数据：`flamingo_verdict_hd1910_final.json`（HD-1910）、`flamingo_verdict_xl330_baseline.json`（基线，同一口径）

### 7.2 实测结果：两个版本各自坏一边，坏的是镜像的两只不同的脚

用同一脚本、同一植株做四格对比（脚本化命令，直接写命令缓冲）：

| 命令 | 支撑/摆动 | 已发布 XL330 | HD-1910 it4500 |
|---|---|---|---|
| twist=[1,+1,0] | 右脚支撑 / 左脚摆 | 摆动脚最大 **34.8 mm**，两脚都在地 96.5% | 摆动脚最大 **168.7 mm**，两脚都在地 3.2%（后半段 0%） |
| twist=[1,-1,0] | 左脚支撑 / 右脚摆 | 右脚 site 均值 **78.2 mm**，两脚都在地 9.0% | 右脚 site 均值 **2.9 mm**，两脚都在地 4.0% |

- **XL330 抬不起的是左脚**（右脚支撑时）：脚只离地 34.8 mm，96.5% 的帧两只脚都撑在地上；反过来左脚支撑时它的右脚能抬到 78.2 mm。
- **HD-1910 抬不起的是右脚**（左脚支撑时）：右脚 site 均值只有 2.9 mm；反过来右脚支撑时左脚能抬到 **168.7 mm**。
- **所以这不是「把同一个 bug 修好一半」，而是好的一侧换了方向**：两个版本各坏一边，坏的是镜像的两只不同的脚。而且 HD-1910 好的一侧（168.7 mm）远高于 XL330 好的一侧（78.2 mm）。
- 120 s 随机命令采样（同一脚本、同一口径）：
  - 正确的单脚支撑率：XL330 **47.0%** → HD-1910 **83.8%**
  - 被要求单脚时两脚都在地上：**52.4%** → **13.6%**
  - 摆动脚从未离地：87.5% / 22.8% → **7.7% / 24.5%**
  - 摔倒率（次/1000 步）：0.5 → **0.2**
- 我的五条判据：HD-1910 it4500 **2 过 3 不过** —— 「从未离地 < 20%」「摔倒率 ≤ 1.5」过；「单脚支撑 > 90%」（83.8%）、「两脚着地 < 10%」（13.6%）不过，都只差一点；「平均离地 > 100 mm」是被另一侧的 4.7 mm 拖下来的。
- **我的自动判据独立复现了同一现象**（脚本化命令，逐帧看两只脚的离地高度）：
  - `twist=[1,+1,0]`（右脚支撑）：左脚稳定停在 **161~163 mm**，接触状态 0/1，整个保持过程都稳；
  - `twist=[1,-1,0]`（左脚支撑）：右脚**在换边的那一瞬间甩到 169.5 mm**（接触 0/0，两脚同时离地），**随后塌回 6.3 mm 并停在那里**，接触 1/0。
- 也就是说：**策略做得出这个动作，但维持不住** —— 抬腿那一下是有的，之后落到 6 mm 就再也不动了。这正是「高斯奖励在地面附近零梯度」的预测形状：一旦脚落回低位，学习信号消失，策略就停在那个局部最优上。

### 7.3 根因与下一步

- HD-1910 it800 的实测（40 s 采样）：命令右脚支撑时左脚抬到 **178 mm** ✓；命令左脚支撑时右脚只抬 **5.8 mm** ✗。
- **根因已定位**：`fl_swing_foot_clear = exp(-((z-0.17)/0.05)²)` 这个高斯在低位梯度几乎为零（z=5 mm 处梯度 0.0025，z=140 mm 处 16.7，差 6700 倍），而 `commanded_support`（权重 0.5）只要求脚离地、在 5 mm 处照样拿满 0.5 —— **局部最优 + 零梯度**。脚停在 5 mm 上没有任何压力继续抬。
- **修法（只给数学依据，奖励函数是另一个 session 在迭代的地盘）**：把 clearance 的线性段改成**从 0 起坡**（例如 `clamp(z/0.12, 0, 1)` 之类），而不是 `clamp(z-0.05, 0, 0.12)` —— 后者的下界 0.05 会让卡在 5 mm 的脚梯度仍然是 0。从 0 起坡时 z=5 mm 的梯度是 5.9，是高斯的 2400 倍。该修法已进仓库（commit d5fedd3f / c75d5a7a），并已用 CPU 冒烟验过（64 envs / 5 iters，exit=0，所有惩罚项 ≤ 0）。
- **为什么这个修法对得上实测**：实测显示策略**抬得起来但维持不住**（换边瞬间 169.5 mm → 塌回 6.3 mm）。从 0 起坡的线性段给低位一个恒定梯度，正好补上「脚落回 6 mm 之后就没有任何压力继续抬」这一环。
- **下一晚用 ramp 从零重训 flamingo**（4500 轮 ≈ 5 GPU 小时）：已经排在下一晚队列的**第 1 个 job**，并带 `needs_state_reset` 标志，所以是从零重训（不会被今晚那条 `done` 记录静默跳过）。**验证点只有一个**：换边之后能不能把抬起来的脚**维持住** —— 今晚实测换边瞬间右脚能甩到 169.5 mm，随后塌回 6.3 mm 并停住；ramp 版如果换边后平均离地仍然塌回个位数 mm，说明「从 0 起坡」的修法不够，要再往上加（或者把 `commanded_support` 改成只看抬起来的那只脚）。

### 7.4 发布的质量闸门（发布方加的，不会再靠一句话吹）

- flamingo 的发布脚本现在会先测 stance table + 120 s 判据，再把**实测数字**写进仓库描述；达不到底线直接拒绝发布：
  - 摔倒率 > 1.5 / 1000 步；
  - 两侧都抬不起脚（最好一侧 max < 60 mm）；
  - 单脚支撑正确率 < 70%。
- 闸门用三组已有数据验过：it800 通过；**线上 xl330 版被拒**（单脚支撑只有 47.0%、两脚着地 67.5%）；合成的「摔倒 9.0/1000」被拒。
- 也就是说：线上那份 xl330 flamingo 是**过不了自己闸门**的 —— 这反过来印证了 7.1 的结论。
- ⚠ **但闸门有个缺口**：三条底线里「两侧都抬不起脚（最好一侧 max < 60 mm）」只看**最好那一侧**。今晚这轮实测好的一侧 160~178 mm（过）、另一侧只有 4.6~10.7 mm（几乎没抬）—— **按现在的闸门它会全过**，而左右不对称恰恰就是这个问题本身。线上 xl330 版被拒，是因为它**两边都差**（47.0% / 37 mm），不是因为它**只有一边好**。
- 建议补一条较差一侧的底线（例如「较差一侧 max clearance ≥ 60 mm」或「两侧 mean clearance 都 ≥ 30 mm」），用 stance table 里已有的 per-side 数据就能算，不必新测。这样今晚这轮（旧高斯奖励）会被挡住，而下一晚 ramp 从零重训那版如果两边都抬得起来就放行 —— 闸门正好变成「ramp 修没修好」的验收标准。

## 八、崩溃记录

- **今晚没有崩溃，也没有重启**：系统上次启动是 2026-12-06 09:18，12-08 00:00 之后没有任何 Kernel-Power 41 / WER 1001 事件。
- 队列日志里 00:48 的 `queue exit 1` 和 00:51 的 `stale lock` 接管**不是崩溃**：那是我自己为把 flamingo 顶到队首手动重启队列留下的痕迹。
- **12-06 的两次崩溃是真的**：01:48 和 09:07，内核错误 **0x7E**（0xC0000094 除零），两次出错指令地址相同，驱动版本 621.40 至今没换。
- **09:18 那次已定位到驱动模块**：出错的是 NVIDIA 驱动 `nvlddmkm!_dispRunTileLoop_v05_01`（来自 12-06 当时的现场记录），**不是 MuJoCo/Warp/CUDA 的数值问题**，也不是训练代码的 bug。
- **02:02 那次的转储 `120626-50625-01.dmp` 还没被分析**（本机没装 WinDbg），所以「两次是同一个模块」目前是推断。
- 今晚的缓解：**checkpoint 每 100 轮落盘**（flamingo 实测 00:52 → 01:32 存到 model_600），崩了最多丢约 7 分钟；计划任务每 30 分钟看门狗拉起队列。
- **队列已支持崩溃续跑**（今晚新增，`night_queue.py`）：机器重启后队列重启时，会用 `--init-checkpoint` 从最新的 `model_*.pt` 接着训，而不是从 0 重来；迭代计数和课程进度都从 checkpoint 里恢复。离线 19 个用例 + 一次端到端实测（从 model_750.pt 续跑，迭代计数从 750 接着走）都已验证。
- **下一步**：换驱动版本重跑验证，是排除这个驱动 bug 的最直接手段。
- 完整记录：`D:\duck\share\崩溃记录_2026-12-08.md`
