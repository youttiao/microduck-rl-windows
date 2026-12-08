# 2026-12-08 夜间：HD-1910 舵机策略（flamingo 抬脚问题）

作者：Argo 会话（发布会话）。GPU 由夜间队列会话独占，本会话只做 CPU 活 + 发布。

## 1. 今晚做了什么

| 事项 | 状态 |
|---|---|
| flamingo 用飞特 HD-1910 M6 重训（4500 轮 × 4096 envs） | 训练中，ETA ~06:04，导出 ~06:06 |
| 抬脚奖励修正（clearance 目标/接触门限/α 斜坡/单脚支撑权重） | 已生效（这一轮用的是修正后的奖励） |
| 左右抬脚不对称的根因定位 | 已定量定位到「策略不驱动右腿抬」 |
| 奖励形状修法（ramp + min_clearance） | 已实现、已 CPU 验证、已提交；**未重训验证** |
| ramp 配置的 CPU 训练冒烟 | **通过**：exit=0、所有 `Episode_Reward/<惩罚项>` ≤ 0 |
| 发布质量闸门（描述里的数字改由实测生成） | 已实现并用 it800 / 线上 xl330 / 合成摔倒三组数据验证 |
| 站点按舵机分版本（筛选器 + 版本配对 + twist 槽说明） | 已上线，线上已核对（hd1910 首个族已配对成功） |
| HD-1910 策略发布链路（manifest 写舵机型号、批量驱动） | 已跑通并发布第一个族 |
| microduck-sim 支持 HD-1910（CPU 预览/渲染） | 已提交 |
| 队列：38 个 HD-1910 孪生族（官方件、只换执行器） | 排队中，09:00 前约能跑完 5~6 个 |
| 下一晚队列（57 个作业） | **已备好**：`D:\duck\share\night_queue_hd1910_next.json` |

> ⚠️ **这轮 4500 轮里没有 ramp 奖励**（查 run 目录 `params/env.yaml` 确认：
> `fl_swing_foot_clear` 没有 `shape`、`fl_single_support_success` 没有 `min_clearance`；
> ramp 提交于 02:41，而开训是 00:52）。所以这一轮出来仍是旧高斯奖励，左右不对称大概率仍在。

## 2. flamingo 的「两只脚着地」：定量结论

### 2.1 线上 XL330 基线（youttiao/microduck-flamingo-cycle，ckpt 2999）
- 摆动脚从未离地占 **52.9%**（右脚支撑侧 87.5%）
- 平均离地高度 右 37.0 mm / 左 63.3 mm
- 形态：**躯干侧倾 25° + 两脚撑地**（假单脚站）

### 2.2 HD-1910 这一轮（it1300 / it1600 中间权重，脚本化命令、从站姿起步）

| 命令 | 支撑脚 | 摆动脚离地 | 躯干侧倾 | 摆动脚离目标姿态 |
|---|---|---|---|---|
| side=+1 | 右脚 | **162~164 mm** | +25.3° | 0.124 rad ✓ |
| side=−1 | 左脚 | **4.6~10.7 mm** | −26.5° | 0.724 rad ✗ |

趋势不改善：it800 5.5 mm → it1300 10.7 mm → it1600 4.6 mm。**这一侧是真的卡住了。**

### 2.3 已排除的可能（都验证过）
1. **镜像姿态不对称** —— 不是：镜像后两侧摆动脚都是 174.6 mm、支撑脚 23.7 mm（逐毫米相同）。
2. **关节限位夹住镜像姿态** —— 不是：左右腿限位互相镜像
   （hip_yaw 左 [−0.436,+0.524] / 右 [−0.524,+0.436]），所有姿态目标都在限位内，最小余量 0.05 rad。
3. **奖励左右不对称** —— 不是：`mdp.py` 用 `torch.where(side>0, right, left)`，命令侧 50/50 采样。
4. **策略读了 side 却不管它** —— 不是：它会按命令侧倾（roll 符号正确）。

### 2.4 真正的机理（两处梯度同时塌掉）
- `fl_swing_foot_clear` = `exp(-((z-0.17)/0.05)^2)`：在地面附近梯度塌掉
  （z=10.5 mm → |梯度| 0.0049 /m；z=140 mm → 16.7 /m，**差 3400 倍**）。
  脚停在 1 cm 时几乎感觉不到「再抬高有奖励」。
- `commanded_support`（权重 0.5）只问「另一只脚离没离地」，**接触传感器分不出 1 cm 和 17 cm**，
  所以「悬停 1 cm」照样拿满这 0.5。
- 同一个状态下 `pose_track` 也失效（右腿髋偏 1.4 rad → exp(−7.8) ≈ 0.003，梯度 0.03/rad）。
- 结论：策略停在「侧倾但脚不抬」的局部最优，而**所有**塑形项在那个状态下都没有梯度。

### 2.5 策略根本没在抬右腿（决定性证据）
同一份策略、同一个脚本，只是命令侧不同，输出的关节角对比目标姿态：

| 关节 | side=+1（策略值 / 目标） | side=−1（策略值 / 目标） |
|---|---|---|
| left_hip_pitch | +1.110 / +1.200 ✓ | −0.129 / −0.258 |
| right_hip_pitch | +0.181 / +0.258 | **+0.199 / −1.200 ✗** |
| right_hip_roll | −0.390 / −0.334 | **+0.393 / −0.300 ✗** |
| 摆动腿离目标姿态 | **0.124 rad** | **0.724 rad** |

→ 不是物理够不到、不是限位、不是镜像错，而是**策略根本没要求抬右腿**。

## 3. 修法（已实现、已验证梯度；效果待重训证明）

训练仓 `microduck_rl`（branch develop）：
- `d5fedd3f` —— `fl_swing_foot_clear` 增加 `shape="ramp"`（从地面线性升到目标，
  梯度恒为 1/target = 5.9 /m，**在 10.5 mm 处比高斯强 1211 倍**）；
  `fl_single_support_success` 增加 `min_clearance`（成功判据要求摆动脚 site ≥ 6 cm）。
- `c75d5a7a` —— 把 `shape="ramp"`（0.17 m 目标）和 `min_clearance`（0.06 m）接进
  flamingo cycle cfg 的奖励项，默认生效。两个函数默认值仍为旧行为，其它任务不受影响。

CPU 验证（2 env，不占显卡）：
- z=10.5 mm：高斯 |梯度| 0.0049 /m，ramp 5.88 /m → **1211 倍**
- 接线后 params 里确有 `shape='ramp'`、`min_clearance=0.06`
- `fl_single_support_success`：只问接触 → [1.0, 0.0]；要求 6 cm → [0.0, 0.0]

**训练侧的 CPU 冒烟（`runs/smoke_new_reward.py`，CUDA_VISIBLE_DEVICES=''，64 envs × 5 iters）**：
- `exit=0` —— ramp 配置能正常训练；
- 所有惩罚项 ≤ 0：`body_ang_vel -0.0669`、`action_rate_l2 -0.1635`、
  `joint_limit_proximity -0.0055`、`self_collisions -0.0052`、`angular_momentum -0.0000`、
  `joint_torque_rate_l2 0.0000`、`stance_side_tilt -0.0001`；
- 其余 `Episode_Reward/*`（com_target、pose_track、swing_foot_clear、commanded_support 等）
  是**奖励项**，符号为正是设计如此，不在检查范围。

**边界（必须说清楚）**：上面 2.x 的测量是**旧高斯奖励下**的权重，它只能证明「这一轮的权重卡住了」，
不能证明 ramp 修得好不好。ramp 要从零重训才有对照意义。

### 3.1 新旧两组数据的直接对比

**A. 120 秒随机命令采样（同一脚本 `final_flamingo_verdict.py`，同一口径）**

| 指标 | 线上 XL330 版（已发布） | HD-1910 it4500（今晚） |
|---|---|---|
| 正确的单脚支撑率 | 47.0% | **83.8%** |
| 被要求单脚时两脚都在地上 | 52.4% | **13.6%** |
| 两脚同时着地 | 67.5% | **55.4%** |
| 摆动脚从未离地（右脚支撑侧 / 左脚支撑侧） | 87.5% / 22.8% | **7.7% / 24.5%** |
| 平均离地（右脚支撑侧） | 37.0 mm | **138.6 mm** |
| 平均离地（左脚支撑侧） | 63.3 mm | 4.7 mm |
| 摔倒率 /1000 步 | 0.5 | **0.2** |

**B. 脚本化命令 + MuJoCo 直连（同一脚本 `measure_feet_rollout.py`，8 秒，同一植株）**

| 命令 | 支撑脚 / 摆动脚 | XL330（线上） | HD-1910 it4500 |
|---|---|---|---|
| twist=[1,+1,0] | 右脚支撑 / 左脚摆 | 摆动脚最大 **34.8 mm**，两脚都在地 **96.5%** | 摆动脚最大 **168.7 mm**，两脚都在地 **3.2%**（后半段 0%） |
| twist=[1,−1,0] | 左脚支撑 / 右脚摆 | 右脚 site 均值 **78.2 mm**，两脚都在地 9.0% | 右脚 site 均值 **2.9 mm**，两脚都在地 4.0% |

→ **两个版本各自坏一边，坏的是镜像的两只不同的脚**：
XL330 版抬不起的是**左脚**（右脚支撑时，34.8 mm、96.5% 两脚着地——这就是「开始时两只脚都着地」的原样）；
HD-1910 版抬不起的是**右脚**（左脚支撑时，2.9 mm）。
→ HD-1910 版**在它能抬的那一侧远好于 XL330 版**（168.7 mm vs 78.2 mm；两脚着地 3.2% vs 96.5%），
整体单脚支撑率也从 47.0% 提到 83.8%；**但它同样只有一侧能站**。

### 3.2 it4500 的左右脚本化命令（从站姿起步）

| 命令 | 支撑脚 | 摆动脚离地 | 躯干侧倾 |
|---|---|---|---|
| side=+1 | 右脚 | **161.7 mm**（max 162.1，100% 帧离地） | +25.5° |
| side=−1 | 左脚 | **5.9 mm**（max 6.1） | −26.4° |

→ 与 it800 / it1300 / it1600 的趋势一致：**这一侧是真卡住了，不随训练变好**。

## 4. 发布与站点

- HD-1910 一律发**新仓库**（XL330 仓库名 + `-hd1910`），公开，不带 `--force`，绝不覆盖已发布仓库。
- manifest 写 `robot.servos`（xl330 / hd1910，真机不读、只给人看）；install class 由任务事实推导并交叉校验。
- 站点：`?servo=xl330|hd1910` 筛选 + 「同一个动作，别的舵机版本」配对（同名去舵机后缀 + 同 owner）。
  线上核对过（2026-12-08 06:23，浏览器实测）：`?servo=hd1910&ours=1` 下 3 条
  —— `flamingo-cycle-hard-hd1910` / `expressive-cmu43t01walk-hd1910` / `expressive-demosway-hd1910`，
  每张卡片都有 `HD-1910` 标签和「另有 XL330 版」链接；flamingo 的 xl330 版就在
  <https://microduck.20231114.xyz/p/flamingo-cycle-hard>。
- **不发布**：轮式底盘那批（`RollerStandUp` / `RollerCrouch` / `RollerSlope` /
  `Velocity-...-Rollers` / `Velocity-Swizzle`）—— 它们训的是轮式鸭子，属于「要新打印件」，
  今晚 RollerStandUp 白跑了一轮（权重留在本地），发布闸门和下一晚队列都已排除。

### 4.1 发布质量闸门（`runs/finish_flamingo.py` + `runs/publish_night_hd1910.py`）

发布前先测量，测量决定两件事：

1. **描述里的数字**：不再是手写的一句话，由实测生成
   （「with the right foot down the swing (left) foot clears the floor by ~14.4 cm on
   average; on the mirrored side it only clears it by ~1.0 cm」）。
2. **发不发**：三条硬底线，任一不满足就**不发**（一个仓库只能放一份 policy.onnx，没有第二次机会）：
   - 摔倒率 ≤ 1.5 / 1000 步；
   - **至少一侧的摆动脚平均离地 ≥ 60 mm**（不是 max —— 较差一侧偶尔抬到 158 mm、
     但平均只有 10 mm，用 max 会把「没抬」说成「抬了」）；
   - 单脚支撑正确率 ≥ 70%。

还有一条**不拦发布、但必须写进描述**的告警：较差一侧平均离地 < 25 mm 时，
描述会追加一句「This version only stands properly on one side —— with the <脚> foot down
the swing foot stays on the floor.」因为「单脚站」是这个策略的全部意义，
只有一半能用这件事，读者必须知道。

闸门用三组已有数据验证过（`runs/test_publish_gate.py`）：
- HD-1910 it800 → **通过**，并被标记为 asymmetric；
- 线上 XL330 版 → **拒绝**（单脚支撑 47.0% < 70%）；
- 合成「摔倒 9.0/1000」→ **拒绝**。

**未决（已问用户）**：今晚这轮 v1 测出来大概率是「一边好一边差」，
发不发由用户拍板。发布决定也可以写进 `D:\duck\runs\flamingo_publish_decision.txt`
（内容以 `no` 开头就不发），收尾流水线会在发布前读它 —— 不用等对话也能叫停。

### 4.2 站点上「两套策略」到底覆盖哪些族

Hub 上 `youttiao` 账号目前共 12 个仓库（11 个 xl330 + 1 个 hd1910）。
**这 11 个 xl330 族的 HD-1910 孪生体全部在今晚队列里**，所以站点能出双版本选择的正好是这 11 个：

flamingo-cycle-hard · expressive-cmu43t01walk · expressive-demosway ·
expressive-cmu01t01playgroundjump · expressive-hmph-r2 · expressive-cmu05t05dancehighkick ·
expressive-cmu05t02dancearms · expressive-spin-flat · expressive-groundpick-flat ·
expressive-tremendous-70 · expressive-cmu09t05run

今晚 GPU 只能跑完 5~6 个族，剩下 6 个要等下一晚（队列已备好）。

### 4.3 多版本支持（站点提交 `c9d97d5`）

「可能有几个版本的选择」这条，站点现在支持了：

- `policy.py` 加 `version_of()`：只有**紧挨着舵机后缀**的 `-vN` 才算版本号
  （`expressive-tremendous-v3` 里的 `-v3` 是它自己的一族，不能当版本）；
- `catalog.py` 的 `servo_label` 带上版本号 → 同一动作的第二个 HD-1910 版本显示成
  「HD-1910 v2」，不会和第一版长得一样；
- 家族配对逻辑没动：task id 键本来就一样，所以 v1 / v2 和 xl330 版自动互链。

线上 1321 条策略今天没有一条会被这个改动影响（0 条命中），纯为以后多版本准备。
两组站点测试（`test_servo_versions` / `test_catalogue_filters`）全过。

## 5. 今晚还剩什么

1. flamingo ~06:06 导出 → 量左右侧 → 过闸门 → 渲预览（twist=[1,+1,0]，真能抬起来的那一侧）→ 发布 → 核对站点。
2. 队列继续跑 38 族里能塞进 09:00 的（估 ~5~6 个，含 flamingo）。
3. **未决**：要不要用 ramp 从零重训 flamingo（4500 轮 ≈ 5 GPU 小时，会挤掉 2~3 个族）。
   注意 TOTAL_ITERS 是轮数**和**课程分段的缩放基准，改短跑要一起改它；
   TOTAL_ITERS=4500 = XL330 的 3000 轮课表 × 1.5，是 HD-1910 刻意的放宽，回退到 3000 等于回到没验证过的节奏。
   （用户答复以夜间队列会话那张卡为准；截至 03:20 尚未答复。）

## 6. 下一晚队列（已备好）

`D:\duck\share\night_queue_hd1910_next.json` —— **51 个作业**（2026-12-08 06:2x 重建），排序即优先级：

1. **flamingo ramp 重训**（第 1 个作业，4500 轮，round 2，`needs_state_reset: true`）——
   今晚这一轮用的还是旧高斯奖励，从零重训才能验收 ramp 修法。
   队列现在会真的执行这个标志（算待跑列表前先清掉 state 里那条 done），不用手工 reset。
2. **双版本族**（xl330 版已在 Hub，网站能出「换个舵机版本」入口）：10 个（+Cmu43 已完成）。
3. **-Rough 族**（同一只鸭子、只换粗糙地面，**不需要新打印件**）：5 个
   —— GroundPick-Rough / SitStand-Rough / StandUp-Rough / VelStand-Rough / Velocity-Rough。
4. 其余 HD-1910 孪生族。

按用户要求排除：`-Feet-`（另一只鸭子，要新打印件）、`-Backlash-`（没有 Feetech+backlash 执行器）、
`GroundGrasp`（要新的抓取物件）、**`Roller*` + `Velocity-Swizzle`**（轮式底盘，不是官方物件，
要新打印件 —— RollerStandUp / RollerCrouch / RollerSlope / Velocity-Rollers 训的是轮式那台鸭子，
Velocity-Swizzle 复用 rollers 机身）。
另排除 `FlamingoCycle`（与 `FlamingoCycleHard` 撞同一个 XL330 仓库名 → 撞同一个 HD-1910 仓库）。

**这 5 个 Rough 族已经用 CPU 冒烟验过**（`runs/smoke_rough_families.py`，64 envs × 5 iters）：
GroundPick-Rough / SitStand-Rough / StandUp-Rough / VelStand-Rough / Velocity-Rough
**5/5 exit=0**，不会在下一晚白占一个槽位。

⚠ **队列的时间估算悲观 1.5 倍**（`contention_for(workers)` 的 ×1.5）：flamingo 估 458.7 min、
实测 306 min。**下一晚要早开队列（00:30 就行）**，否则按估算 flamingo 重训塞不进 09:00 截止。

跑法（沿用同一个 state 文件，断了的作业能续训）：
```powershell
D:\duck\repos\microduck_rl\.venv\Scripts\python.exe D:\duck\setup\night_queue.py `
  --queue D:\duck\share\night_queue_hd1910_next.json `
  --state  D:\duck\share\night_state_hd1910.json `
  --deadline 09:00 --workers 2
```
生成脚本：`D:\duck\runs\build_next_night_queue.py`（`--dry-run` 只打印不写；
`--no-flamingo-retrain` 可以把重训那个作业去掉）。
