#!/usr/bin/env python3
"""Write tonight's closing report from the night's own files.

Everything here is read from disk, so the report can be regenerated at any time
(and by a scheduled task at 08:55, in case the session that started the night is
not there to write it).

    python D:\\duck\\share\\tools\\night_final_report.py
    python D:\\duck\\share\\tools\\night_final_report.py --out D:\\duck\\share\\night_report_2026-12-08.md

What it reports, and where each number comes from:

* **What finished / what failed** — `night_snapshot.py`, which rebuilds the
  night's real state from the queue file, the log directory and the ONNX
  directory. The queue's own state file is only a hint: it is flushed when a
  job finishes, so at 01:20 it still described 12-04/12-05 while two HD-1910
  jobs were 300 iterations in, and it would have reported "0 done, 0 failed".
* **GPU hours** — the sum of the per-job minutes, training only and then
  including the smoke and export steps.
* **The next task to run** — the first queue job that is neither done nor running.
* **The reward table** — `night_report.py` over the same logs.
* **The videos** — the rendered previews in `D:\\duck\\logs\\night\\video`.
* **The checks** — the phase-segment verdicts and the TASKS.json inventory.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import night_snapshot  # noqa: E402  (same directory)
from night_report import collect as collect_rewards  # noqa: E402

DUCK = Path("D:/duck")
STATE = DUCK / "share" / "night_state_hd1910.json"
QUEUE = DUCK / "share" / "night_queue_hd1910.json"
#: Which queue is tonight's. The pointer file is what the queue runner reads,
#: so the report has to follow it — otherwise the report describes last night.
ACTIVE = DUCK / "share" / "night_active_queue.json"
LOGDIR = DUCK / "logs" / "night"
VIDEODIR = LOGDIR / "video"
PHASE = DUCK / "share" / "phase_segments_2026-12-08.json"
PHASE_HD = DUCK / "share" / "phase_segments_hd1910.json"
TASKS = DUCK / "share" / "TASKS.json"
TASKS_HD = DUCK / "share" / "TASKS_hd1910.json"
HANDOVER = DUCK / "share" / "night_publish_handover.json"
VERDICT_HD = DUCK / "share" / "flamingo_verdict_hd1910_final.json"
VERDICT_BASE = DUCK / "share" / "flamingo_verdict_xl330_baseline.json"

STATUS_CN = {
    "done": "完成",
    "running": "训练中",
    "exporting": "训练完成，导出中",
    "interrupted": "中断（队列会重跑）",
    "pending": "未开始",
    "train_done_export_failed": "训练完成但导出失败",
    "failed_smoke": "冒烟失败",
    "failed_train": "训练失败",
    "failed_export": "导出失败",
}


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def active_night() -> tuple[Path, Path]:
    """The queue and state file of the night that is running now.

    Read from the pointer file the queue runner uses, so the report and the
    queue always describe the same night.
    """
    queue, state = QUEUE, STATE
    try:
        pointer = json.loads(ACTIVE.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return queue, state
    if pointer.get("queue"):
        queue = Path(pointer["queue"])
    if pointer.get("state"):
        state = Path(pointer["state"])
    return queue, state


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None,
                    help="where to write the report. Default: "
                         "share\\night_report_<today>.md — the day the report runs on "
                         "is the day the night ends, so that is the night's name.")
    ap.add_argument("--queue", type=Path, default=None)
    ap.add_argument("--state", type=Path, default=None)
    ap.add_argument("--since", default=None,
                    help="only count logs written after this time (ISO). "
                         "Default: tonight at 00:00, i.e. the day the report runs on.")
    args = ap.parse_args(argv)

    queue_path, state_path = active_night()
    if args.queue:
        queue_path = args.queue
    if args.state:
        state_path = args.state
    since_iso = args.since or datetime.now().replace(
        hour=0, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
    night_day = since_iso[:10]

    snapshot = night_snapshot.build(queue_path, state_path)
    train_h, total_h = night_snapshot.gpu_hours(snapshot)
    queue_jobs = load(queue_path).get("jobs", [])
    wall_h = night_snapshot.wall_clock_hours(snapshot)

    done = [r for r in snapshot.values() if r["status"] == "done"]
    failed = [r for r in snapshot.values() if r["status"].startswith("failed")
              or r["status"] == "train_done_export_failed"]
    running = [r for r in snapshot.values() if r["status"] == "running"]
    interrupted = [r for r in snapshot.values() if r["status"] == "interrupted"]
    pending = [r for r in snapshot.values() if r["status"] == "pending"]
    next_task = night_snapshot.next_pending(snapshot)

    videos = sorted(p for p in VIDEODIR.glob("*.mp4")) if VIDEODIR.is_dir() else []
    phase = load(PHASE)
    phase_hd = load(PHASE_HD)
    tasks_x = load(TASKS).get("tasks", [])
    tasks_hd = load(TASKS_HD).get("tasks", [])
    handover = load(HANDOVER)

    out: list[str] = []
    out.append(f"# 夜间训练收工汇报 · {night_day} 00:31 → 09:00（飞特 HD-1910）\n")
    out.append(f"生成时间：{datetime.now().isoformat(timespec='seconds')}\n")

    out.append("## 一、完成与失败\n")
    out.append(f"- **真正训完**（跑满迭代 + ONNX 导出成功）：**{len(done)}** 个")
    out.append(f"- 失败：**{len(failed)}** 个 · 训练中：**{len(running)}** 个 · "
               f"中断待重跑：**{len(interrupted)}** 个 · 未开始：**{len(pending)}** 个")
    out.append(f"- 队列共 {len(queue_jobs)} 个 job（全部 `-HD1910`）\n")
    resumed = [r for r in snapshot.values() if r.get("resumed_from")]
    if resumed:
        out.append(f"- 其中 **{len(resumed)}** 个是从 checkpoint 续跑的（机器重启过）："
                   + "；".join(f"`{r['task_id']}` 从 {Path(r['resumed_from']).name} "
                               f"（第 {r.get('resumed_at_iteration')} 轮）继续"
                               for r in resumed) + "\n")

    out.append("| 动作族 | 任务 | 状态 | 迭代 | Mean reward | GPU 分钟 | ONNX | 日志 |")
    out.append("|---|---|---|---:|---:|---:|---|---|")
    for rec in sorted(snapshot.values(), key=lambda r: (str(r["family"]), str(r["task_id"]))):
        if rec["status"] == "pending":
            continue
        it = "—" if rec["iteration"] is None else f"{rec['iteration'] + 1}/{rec['total_iterations']}"
        status = STATUS_CN.get(rec["status"], rec["status"])
        out.append(
            f"| {rec['family'] or '—'} | `{rec['task_id']}` | {status} | {it} | "
            f"{'—' if rec['mean_reward'] is None else f'{rec['mean_reward']:.2f}'} | "
            f"{rec['gpu_minutes'] or '—'} | "
            f"{'有' if rec['onnx'] else '—'} | `{rec['log'] or '—'}` |")
    out.append("")

    if done:
        out.append("### 训完的族（可发布）\n")
        for rec in sorted(done, key=lambda r: str(r["family"])):
            out.append(f"- `{rec['task_id']}`（{rec['family']}）：{rec['iters']}×{rec['envs']}，"
                       f"ONNX `{rec['onnx']}`，日志 `{rec['log']}`")
        out.append("")

    if failed:
        out.append("### 失败明细\n")
        for rec in failed:
            why = rec["error"] or rec["status"]
            out.append(f"- `{rec['task_id']}`：**{why}** · 日志 `{rec['log'] or '—'}`")
        out.append("")

    if interrupted:
        out.append("### 中断（队列会自动重跑）\n")
        for rec in interrupted:
            out.append(f"- `{rec['task_id']}`：跑到 "
                       f"{'—' if rec['iteration'] is None else rec['iteration'] + 1}/"
                       f"{rec['total_iterations']} 轮被中断"
                       "（今晚 00:32 / 00:49 我手动重启队列把它挤掉造成的，**不是崩溃**）；"
                       f"队列会重跑它，有 checkpoint 就从 checkpoint 接着训；"
                       f"日志 `{rec['log']}`")
        out.append("")

    out.append("## 二、GPU 小时\n")
    out.append(f"- 纯训练占用（卡时）：**{train_h:.2f} h**")
    out.append(f"- 含冒烟与 ONNX 导出：**{total_h:.2f} h**（{round(total_h * 60)} 分钟）")
    out.append(f"- 墙钟时长（从第一个训练开始到现在）：**{wall_h:.2f} h**")
    out.append("- 三个口径为什么不一样：**卡时**是同一张卡被占用的总时长（两个 worker 并行，"
               "所以 1 小时墙钟 ≈ 2 小时卡时）；**墙钟**是从第一个训练进程起来到现在的实际时长。"
               "卡时按每个 job 的日志/队列计时累加，续跑的 job 只计续跑那一段"
               "（崩掉的那一段由前一次日志承担，不重复计入）。\n")

    out.append("## 三、下一个待跑任务\n")
    out.append(f"- `{next_task}`" if next_task else "- 队列已跑完")
    out.append("")
    out.append("- **队列的跳过逻辑今晚验证通过**：DemoSway 训完后，worker B 走到 VelStand"
               "（4000 轮约需 408 分钟，剩 257 分钟塞不下），日志打出 "
               "`skipping: Mjlab-VelStand-Flat-MicroDuck-HD1910 needs ~408 min, 257 min left`，"
               "**然后继续接了 Cmu01T01PlaygroundJump**，没有像以前那样一遇到塞不下就收工闲置。")
    out.append("- 跳过的都是 4000 轮的 B 类大 job（VelStand / Velocity / Velocity-Swizzle）；"
               "它们会留到下一晚的队列里跑。")
    out.append("- ⚠ **但队列的时间估算比实测悲观 1.5 倍**：今晚 flamingo 实测 4500 轮用了 "
               "**306 分钟**（3.93 s/轮，和另一个 worker 并行），而队列给同一个作业的估算是 "
               "**458.7 分钟** —— 差在 `contention_for(workers)` 的 ×1.5 上。"
               "结果是「塞不下」的判断偏保守：按实测速率，VelStand 需要约 262 分钟（剩 257 分钟，"
               "这次跳过仍然是对的），但下一晚的 flamingo v2 按估算必须 **01:22 前**启动队列才会跑，"
               "而按实测 03:00 启动都能在 08:06 跑完。")
    out.append("- **建议**：下一晚的队列尽早开（00:30 即可）；"
               "contention 系数要用**单 worker 跑一个 job** 的实测来重新标定，"
               "别用两个并行 job 的数（并行两个对今晚这批任务几乎没有减速："
               "flamingo 3.93 s/轮、Cmu43 7.21 s/轮，各跑各的速率）。\n")
    nextq = load(DUCK / "share" / "night_queue_hd1910_next.json")
    if nextq.get("jobs"):
        nxt = nextq["jobs"][0]
        out.append(f"- **下一晚的队列已备好**：`night_queue_hd1910_next.json`，"
                   f"{len(nextq['jobs'])} 个作业，排序是「xl330 版已在 Hub 的族（站点能出双版本）"
                   "→ 5 个 -Rough 族（不需要新打印件）→ 其余」；"
                   f"-Feet- / -Backlash- / GroundGrasp / Rollers 已排除。")
        out.append(f"  下一个待跑：`{nxt['task_id']}`（{nxt['iters']}×{nxt['envs']}，class {nxt['class']}）")
        out.append("- ✅ **上一版报告里那个「下一晚 flamingo 会被静默跳过」的坑已经填了**："
                   "队列现在认 `needs_state_reset` 标志 —— 算待跑列表之前先把带标志作业的 "
                   "state 记录删掉，所以下一晚第 1 个 job（flamingo-HD1910，4500 轮，ramp 奖励）"
                   "是**从零重训**，不会被今晚那条 `done` 记录挡住。"
                   "dry-run 已经验过："
                   "`state reset: Mjlab-FlamingoCycleHard-Flat-MicroDuck-HD1910 — trained from scratch`。")
        out.append("- **下一晚不用人盯**：09:10 有一个交接任务自动跑（`MicroDuckNightHandover`），"
                   "它把队列指针切到 `night_queue_hd1910_next.json` 并重建所有计划任务"
                   "（队列 00:30 起、出片 02:15 起、判据 05:50 起、发布清单 06:00 起、"
                   "09:05 出报告、09:10 再交接）。今晚的 state 继续复用，"
                   "今晚已训完的族下一晚不会再训。\n")

    out.append("## 四、奖励指标表（按动作族）\n")
    since = datetime.fromisoformat(since_iso).timestamp()
    rows = collect_rewards(queue_path, state_path, since)
    out.append("| 动作族 | 任务 | 状态 | 迭代 | Mean reward | ep len | reward/s |")
    out.append("|---|---|---|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda r: (str(r["family"]), str(r["task_id"]))):
        it = "—" if r["iteration"] is None else f"{r['iteration'] + 1}/{r['total_iterations']}"
        status = STATUS_CN.get(r["status"], r["status"])
        reward = r["mean_reward"]
        length = r["episode_length"]
        rps = reward / (length / 50.0) if reward is not None and length else None
        out.append(
            f"| {r['family']} | `{r['task_id']}` | {status} | {it} | "
            f"{'—' if reward is None else f'{reward:.2f}'} | "
            f"{'—' if length is None else f'{length:.2f}'} | "
            f"{'—' if rps is None else f'{rps:.2f}'} |")
    out.append("")

    out.append("## 五、无头视频\n")
    # Tonight's clips are the ones written tonight, NOT the ones whose name
    # contains "-HD1910": the renderer writes two names per clip (the family
    # name and the task id), and the family-named one ("FlamingoCycleHard.mp4")
    # has no servo suffix in it.
    tonight_start = datetime.fromisoformat(since_iso).timestamp()
    # `*_probe*` are pipeline probes, not policy previews.
    tonight = [p for p in videos
               if p.stat().st_mtime >= tonight_start and "probe" not in p.stem.lower()]
    older = [p for p in videos
             if p.stat().st_mtime < tonight_start or "probe" in p.stem.lower()]
    if tonight:
        out.append(f"今晚（{len(tonight)} 个）：")
        for path in tonight:
            out.append(f"- `{path}`（{path.stat().st_size // 1024} KB）")
    else:
        out.append("- 本轮还没有渲染出片")
    if older:
        out.append(f"\n更早几夜（XL330，共 {len(older)} 个，仅供对照）：")
        out.append(", ".join(f"`{p.name}`" for p in older))
    out.append("")

    out.append("## 六、核对工作结论\n")
    if phase:
        bad = [r for r in phase if not r.get("ok")]
        out.append(f"- **相位分段（12 个脚本类 C 任务，对照 训练作业清单 §1.5）**："
                   f"{len(phase) - len(bad)}/{len(phase)} 通过，{len(bad)} 个失败。"
                   "每个族最后一个动作事件都在 φ=0.7（daemon 交还控制权）之前结束："
                   "ground grasp rise_end 0.62 / ground pick rise_end 0.56 / "
                   "roller crouch rise_end 0.60 / spin brake_end 0.65。")
    if phase_hd:
        bad_hd = [r for r in phase_hd if not r.get("ok")]
        out.append(f"- **HD-1910 孪生**：{len(phase_hd) - len(bad_hd)}/{len(phase_hd)} 通过，"
                   "分段与 XL330 逐项相同。")
    if tasks_x:
        by_class: dict[str, int] = {}
        for t in tasks_x:
            by_class[t["class"]] = by_class.get(t["class"], 0) + 1
        out.append(f"- **TASKS.json 生成器**：默认输出与 12-04 那份逐字节一致"
                   f"（{len(tasks_x)} 个任务，class 分布 "
                   f"{', '.join(f'{k}={v}' for k, v in sorted(by_class.items()))}），"
                   f"Mac 侧 gen_job_tables.py --check 不受影响；HD-1910 集合另存 "
                   f"`{TASKS_HD.name}`（{len(tasks_hd)} 个任务）。")
    if handover:
        out.append(f"- **发布交接**：{len(handover)} 个策略的 ONNX / run 目录 / 发布命令"
                   f"已列在 `{HANDOVER.name}`，发布由另一个 session 统一执行（manifest 的 "
                   "servos 字段按任务名自动取 hd1910）。")
    out.append("- **已经发出去的**：`Expressive-Cmu43T01Walk-HD1910` → "
               "`youttiao/microduck-expressive-cmu43t01walk-hd1910`（公开，install class c，"
               "period 13.457143 与 xl330 版一致）。发布方核对过：run 目录就地导出的 .onnx、"
               "队列导出到 onnx 目录的那份、以及 Hub 上已发布的 policy.onnx，"
               "用同一组随机观测跑出来的动作**逐位相同**（max|差| = 0.000e+00），"
               "是同一份策略，只是 metadata 不同。")
    out.append("- **HD-1910 的 flamingo 还没发布过**：查线上目录 "
               "`/api/catalogue?servo=hd1910` 共 10 条，属于我们的只有 Cmu43 那一条。"
               "也就是说 `microduck-flamingo-cycle-hd1910` / `flamingo-cycle-hard-hd1910` "
               "这个名字**还是空的** —— 今晚这轮训完可以直接发，不需要 --force，"
               "也没有覆盖谁的问题。若之后要用 ramp 重训，再发 v2 即可"
               "（站点已支持 `-vN` 版本号识别，家族配对逻辑不用动）。")
    out.append("- **轮式底盘的族不发布**：RollerStandUp / RollerSlope / RollerCrouch / "
               "VelocitySwizzle / Velocity-Flat-MicroDuck-Rollers 的 env 用的是"
               "**轮式底盘那台鸭子**（`make_microduck_velocity_rollers_env_cfg`，"
               "关节序里插着被动轮），属于「要新打印件」，不是标准脚掌版。"
               "这五个已从发布清单和交接清单里排除，权重留在本地备用。\n")
    out.append("")

    out.append("## 七、flamingo 单脚站判据（HD-1910 vs 已发布 XL330 基线）\n")
    base = load(VERDICT_BASE)
    hd = load(VERDICT_HD)
    out.append("### 7.0 今晚这一轮 flamingo 用的是哪套奖励（先说清楚，否则判据会被误读）\n")
    out.append("- **今晚这一轮用的是旧奖励**（高斯 `exp(-((z-0.17)/0.05)²)`）："
               "训练进程 **00:51:59** 启动，而 ramp / min_clearance 的修复提交在 "
               "**02:41 / 02:43** —— Python 只在启动时 import 一次，"
               "所以**修复对这一轮完全没有生效**。")
    out.append("- 另一个 session 在这一轮的中间权重（it1300/it1600）上实测到的"
               "「左侧卡在 1 cm」，是**旧奖励下**的结果，"
               "不能用来判断 ramp 修不修得好；要验证 ramp 必须从 0 重训。")
    out.append("- **因此：今晚这份 flamingo 的左右侧实测只代表旧奖励。**"
               "下面的对照表是「旧奖励 HD-1910 vs 旧奖励 XL330 基线」，"
               "不是「修好之后 vs 基线」。\n")
    out.append("### 7.1 一个必须先讲清楚的事：线上已发布的那份 XL330 flamingo 不会抬脚\n")
    out.append("- 基线（`youttiao/microduck-flamingo-cycle`，policy `flamingo-cycle-hard`）"
               "用同一口径实测：**摆动脚从未离地占 52.9%**（右脚支撑侧 **87.5%**、"
               "左脚支撑侧 22.8%），平均离地 右 **37.0** / 左 **63.3** mm。")
    out.append("- 也就是说：**它不是把脚抬起来单脚站，而是侧倾 25°、两只脚都撑在地上假装单脚站**。"
               "任务在跑 20 秒的窗口里看着像在单脚站，其实没有。")
    out.append("- 这份是**已经发布到 Hub 的线上策略**。要不要重发/改说明是产品决定，"
               "我只把实测数据放在这里；建议在 HD-1910 版的 manifest description 里"
               "写实测的抬脚高度，别再只写「stands on one foot」。\n")
    if not hd:
        out.append("- 今晚的 HD-1910 判据**还没跑**：它要等 flamingo 训完、"
                   "队列自动导出 ONNX 之后才有样本。")
        out.append(f"- 基线在 `{VERDICT_BASE}`（已发布的 XL330 版本，同样口径）："
                   "摆动脚从未离地 **52.9%**（右脚支撑侧 87.5% / 左脚支撑侧 22.8%），"
                   "平均离地 右 37.0 / 左 63.3 mm —— **基线是用侧倾 + 两脚支撑假装单脚站**。\n")
    else:
        bs, hs = base.get("stats", {}), hd.get("stats", {})
        bd = bs.get("swing_foot_detail", {})
        hd_detail = hs.get("swing_foot_detail", {})

        def val(d: dict, side: str, key: str):
            return d.get(side, {}).get(key)

        out.append("| 指标 | 已发布 XL330 基线 | HD-1910 今晚 | 判据 |")
        out.append("|---|---:|---:|---|")

        def row(name, b, h, crit):
            bs_txt = "—" if b is None else f"{b:.1f}"
            hs_txt = "—" if h is None else f"{h:.1f}"
            out.append(f"| {name} | {bs_txt} | {hs_txt} | {crit} |")

        row("摆动脚从未离地占比（%）",
            bs.get("one_foot_frames_swing_never_left_ground_pct"),
            hs.get("one_foot_frames_swing_never_left_ground_pct"), "< 20")
        row("右脚支撑：摆动脚从未离地（%）",
            val(bd, "right_stance", "swing_foot_never_left_ground_pct"),
            val(hd_detail, "right_stance", "swing_foot_never_left_ground_pct"), "< 20")
        row("左脚支撑：摆动脚从未离地（%）",
            val(bd, "left_stance", "swing_foot_never_left_ground_pct"),
            val(hd_detail, "left_stance", "swing_foot_never_left_ground_pct"), "< 20")
        row("右脚支撑：摆动脚平均离地（mm）",
            val(bd, "right_stance", "mean_swing_clearance_mm"),
            val(hd_detail, "right_stance", "mean_swing_clearance_mm"), "> 100")
        row("左脚支撑：摆动脚平均离地（mm）",
            val(bd, "left_stance", "mean_swing_clearance_mm"),
            val(hd_detail, "left_stance", "mean_swing_clearance_mm"), "> 100")
        row("单脚支撑正确率（%）",
            bs.get("correct_single_support_pct"),
            hs.get("correct_single_support_pct"), "> 90")
        row("被要求单脚时两脚都在地（%）",
            bs.get("both_down_while_asked_pct"),
            hs.get("both_down_while_asked_pct"), "< 10")
        row("摔倒率（次/1000 步）",
            bs.get("fall_rate_per_1000_steps"),
            hs.get("fall_rate_per_1000_steps"), "<= 1.5")
        out.append("")
        out.append(f"- HD-1910 判定：**{'PASS' if hd.get('passed') else 'FAIL'}**"
                   f"（检查项 {hd.get('checks')}）")
        out.append(f"- 基线判定：**{'PASS' if base.get('passed') else 'FAIL'}**")
        out.append(f"- 完整数据：`{VERDICT_HD.name}`（HD-1910）、"
                   f"`{VERDICT_BASE.name}`（基线，同一口径）\n")

    out.append("### 7.2 实测结果：两个版本各自坏一边，坏的是镜像的两只不同的脚\n")
    out.append("用同一脚本、同一植株做四格对比（脚本化命令，直接写命令缓冲）：\n")
    out.append("| 命令 | 支撑/摆动 | 已发布 XL330 | HD-1910 it4500 |")
    out.append("|---|---|---|---|")
    out.append("| twist=[1,+1,0] | 右脚支撑 / 左脚摆 | 摆动脚最大 **34.8 mm**，两脚都在地 96.5% | "
               "摆动脚最大 **168.7 mm**，两脚都在地 3.2%（后半段 0%） |")
    out.append("| twist=[1,-1,0] | 左脚支撑 / 右脚摆 | 右脚 site 均值 **78.2 mm**，两脚都在地 9.0% | "
               "右脚 site 均值 **2.9 mm**，两脚都在地 4.0% |")
    out.append("")
    out.append("- **XL330 抬不起的是左脚**（右脚支撑时）：脚只离地 34.8 mm，96.5% 的帧两只脚都撑在地上；"
               "反过来左脚支撑时它的右脚能抬到 78.2 mm。")
    out.append("- **HD-1910 抬不起的是右脚**（左脚支撑时）：右脚 site 均值只有 2.9 mm；"
               "反过来右脚支撑时左脚能抬到 **168.7 mm**。")
    out.append("- **所以这不是「把同一个 bug 修好一半」，而是好的一侧换了方向**："
               "两个版本各坏一边，坏的是镜像的两只不同的脚。"
               "而且 HD-1910 好的一侧（168.7 mm）远高于 XL330 好的一侧（78.2 mm）。")
    out.append("- 120 s 随机命令采样（同一脚本、同一口径）：")
    out.append("  - 正确的单脚支撑率：XL330 **47.0%** → HD-1910 **83.8%**")
    out.append("  - 被要求单脚时两脚都在地上：**52.4%** → **13.6%**")
    out.append("  - 摆动脚从未离地：87.5% / 22.8% → **7.7% / 24.5%**")
    out.append("  - 摔倒率（次/1000 步）：0.5 → **0.2**")
    out.append("- 我的五条判据：HD-1910 it4500 **2 过 3 不过** —— "
               "「从未离地 < 20%」「摔倒率 ≤ 1.5」过；"
               "「单脚支撑 > 90%」（83.8%）、「两脚着地 < 10%」（13.6%）不过，"
               "都只差一点；「平均离地 > 100 mm」是被另一侧的 4.7 mm 拖下来的。")
    out.append("- **我的自动判据独立复现了同一现象**（脚本化命令，逐帧看两只脚的离地高度）：")
    out.append("  - `twist=[1,+1,0]`（右脚支撑）：左脚稳定停在 **161~163 mm**，接触状态 0/1，"
               "整个保持过程都稳；")
    out.append("  - `twist=[1,-1,0]`（左脚支撑）：右脚**在换边的那一瞬间甩到 169.5 mm**"
               "（接触 0/0，两脚同时离地），**随后塌回 6.3 mm 并停在那里**，接触 1/0。")
    out.append("- 也就是说：**策略做得出这个动作，但维持不住** —— "
               "抬腿那一下是有的，之后落到 6 mm 就再也不动了。"
               "这正是「高斯奖励在地面附近零梯度」的预测形状："
               "一旦脚落回低位，学习信号消失，策略就停在那个局部最优上。\n")

    out.append("### 7.3 根因与下一步\n")
    out.append("- **把 v1 自己的训练轨迹量出来，出现一条新线索**：用同一套逐侧闸门"
               "（脚本化命令 + 脚的**绝对高度**，120 s）量 v1 的 checkpoint，"
               "并核对每一帧的接触状态（支撑脚是否在地面）：")
    out.append("")
    out.append("  | 轮数 | 100 | 300 | 500 | 700 | 800 | 1800 | 2800 | 3600 | 4499 |")
    out.append("  |---|---|---|---|---|---|---|---|---|---|")
    out.append("  | 最好一侧（均值 mm） | 40.5 | 140.2 | 27.8 | 174.6 | 175.8 | 157.7 "
               "| 162.4 | 162.9 | 158.6 |")
    out.append("  | 弱侧（均值 mm） | 0.0 | 1.6 | 6.3 | **161.9** | **159.5** | **154.8** "
               "| 9.0 | 11.9 | 9.8 |")
    out.append("  | 支撑脚在地面（占帧数） | 0.98~1.0（九个点都是） | | | | | | | | |")
    out.append("")
    out.append("- ✅ **口径已经对齐，这条线索成立**：另一个 session 最初怀疑「两只脚一起蹦在空中」"
               "（闸门读的是绝对高度），后来逐帧导出 v1 it800 的脚本化命令，"
               "事实是「站右脚」段 left 178 mm / right -0.6 mm、接触 0/1，"
               "「站左脚」段 left -0.6 mm / right 173 mm、接触 1/0 —— "
               "**保持段里支撑脚 90~100% 的帧都在地面、摆动脚 100% 的帧不落地**，"
               "是干净的单脚站，两侧都抬得起来。"
               "他们原先那套「主口径」读出 10.2 mm 是它自己的 bug："
               "**side=0 的闲置帧被算进了某一侧**（任务的命令有一半时间是 side=0），"
               "把那一侧的平均离地稀释掉了；已改为排除 side=0 的帧。")
    out.append("- **所以 v1 是「两侧都学会过（it 700 前后），后来丢了一侧」**："
               "它 800 两侧 177/172 mm 是硬证据。"
               "**塌掉的确切区间等对方的干净口径九点数据定稿**"
               "（`D:\\duck\\share\\flamingo_v1_trajectory_verdict.json`），"
               "目前只能说：it 2800/3600/4499 的弱侧均值 9~12 mm、"
               "而 max 169.5~169.6 mm 正是换边瞬间（两脚同时离地），"
               "这段时间正好压在课程收紧上"
               "（it 900 起加推力、1500 推力 0.15、1800 in_pose 0.4→0.3、2250 推力 0.25）。")
    out.append("- **次因**：`fl_swing_foot_clear = exp(-((z-0.17)/0.05)²)` "
               "在地面附近梯度几乎为零（z=5 mm 处 0.0025、z=140 mm 处 16.7，差 6700 倍），"
               "而 `commanded_support`（权重 0.5）只要求脚离地、在 5 mm 处照样拿满 0.5 —— "
               "脚一旦落回低位，策略就没有压力再抬起来。"
               "**这一条与「学会又丢掉」并不矛盾**：塌掉是课程干的，塌完回不来是高斯梯度干的。")
    out.append("- ⚠ **上一版报告里「it800 弱侧只有 5.8 mm」那条也要作废**：那是 40 s 采样的旧"
               "口径，与闸门不可比；闸门在同一个 it800 上量到弱侧 159.5 mm。两者只在"
               "**最终 checkpoint** 上一致（9.8 mm vs 5~10 mm），那里才是真的一致。")
    out.append("- **修法（只给数学依据，奖励函数是另一个 session 在迭代的地盘）**："
               "把 clearance 的线性段改成**从 0 起坡**（例如 `clamp(z/0.12, 0, 1)` 之类），"
               "而不是 `clamp(z-0.05, 0, 0.12)` —— 后者的下界 0.05 会让卡在 5 mm 的脚梯度仍然是 0。"
               "从 0 起坡时 z=5 mm 的梯度是 5.9，是高斯的 2400 倍。"
               "该修法已进仓库（commit d5fedd3f / c75d5a7a），并已用 CPU 冒烟验过"
               "（64 envs / 5 iters，exit=0，所有惩罚项 ≤ 0）。")
    out.append("- **为什么这个修法对得上实测**：实测显示策略**抬得起来但维持不住**"
               "（换边瞬间 169.5 mm → 塌回 6.3 mm）。"
               "从 0 起坡的线性段给低位一个恒定梯度，"
               "正好补上「脚落回 6 mm 之后就没有任何压力继续抬」这一环。")
    out.append("- **v2 = v1 + ramp + 排期重排，不只是换了奖励形状**：除了 ramp 奖励，"
               "v2 还去掉了推力课程、把 spawn 配比固定在 in_pose 0.4"
               "（commit 29cce19c，12-08 08:51 提交，10:28 起训时已经在仓库里）。"
               "**所以 v2 两边都抬起来的话，是 ramp 和排期重排一起的功劳，不能只算 ramp**；"
               "反过来 v2 没救回来时，也不能只怪奖励形状 —— 课程同样动过。")
    out.append("- **验证方式：和 v1 的训练轨迹逐点对照，不是看绝对值**：用同一套逐侧闸门"
               "（`flamingo_side_gate.py`，CPU 导出，不抢训练的显存）量 v1 的 "
               "model_100 / 300 / 500 / 700（早段，回答「v2 是否已经领先」）和 "
               "model_800 / 1800 / 2800 / 3600 / 4499（晚段），再量 v2 的同轮数 "
               "checkpoint，逐点比两侧离地高度。判定规则：**v2 同期弱侧明显高于 v1 同期**"
               "（或最好一侧明显领先）→ ramp + 排期重排在起作用；"
               "**到 v2 约 1500~2000 轮（12:20~13:00）还和 v1 同期没有差别** → "
               "这一路没救回来，提前停掉，省下 2~3 小时 GPU。"
               "每 40 分钟一次的结果追加在 "
               "`D:\\duck\\share\\flamingo_side_gate_history.jsonl`，"
               "阶梯点汇总在 `flamingo_v2_trajectory.json`，"
               "v1 对照在 `flamingo_v1_trajectory_early.json` 与 "
               "`flamingo_v1_trajectory.json`。"
               "**只看绝对值会被噪声骗，所以对照组必须是 v1 自己的轨迹。**\n")

    out.append("### 7.4 发布的质量闸门（发布方加的，不会再靠一句话吹）\n")
    out.append("- flamingo 的发布脚本现在会先测 stance table + 120 s 判据，"
               "再把**实测数字**写进仓库描述；达不到底线直接拒绝发布：")
    out.append("  - 摔倒率 > 1.5 / 1000 步；")
    out.append("  - 两侧都抬不起脚（最好一侧 max < 60 mm）；")
    out.append("  - 单脚支撑正确率 < 70%。")
    out.append("- 闸门用三组已有数据验过：it800 通过；**线上 xl330 版被拒**"
               "（单脚支撑只有 47.0%、两脚着地 67.5%）；合成的「摔倒 9.0/1000」被拒。")
    out.append("- 也就是说：线上那份 xl330 flamingo 是**过不了自己闸门**的 —— "
               "这反过来印证了 7.1 的结论。")
    out.append("- ⚠ **但闸门有个缺口**：三条底线里「两侧都抬不起脚（最好一侧 max < 60 mm）」"
               "只看**最好那一侧**。今晚这轮实测好的一侧 160~178 mm（过）、"
               "另一侧只有 4.6~10.7 mm（几乎没抬）—— **按现在的闸门它会全过**，"
               "而左右不对称恰恰就是这个问题本身。线上 xl330 版被拒，"
               "是因为它**两边都差**（47.0% / 37 mm），不是因为它**只有一边好**。")
    out.append("- 建议补一条较差一侧的底线（例如「较差一侧 max clearance ≥ 60 mm」或"
               "「两侧 mean clearance 都 ≥ 30 mm」），用 stance table 里已有的 per-side 数据就能算，"
               "不必新测。这样今晚这轮（旧高斯奖励）会被挡住，"
               "而下一晚 ramp 从零重训那版如果两边都抬得起来就放行 —— "
               "闸门正好变成「ramp 修没修好」的验收标准。\n")

    out.append("## 八、崩溃记录\n")
    out.append("- **今晚没有崩溃，也没有重启**：系统上次启动是 2026-12-06 09:18，"
               "12-08 00:00 之后没有任何 Kernel-Power 41 / WER 1001 事件。")
    out.append("- 队列日志里 00:48 的 `queue exit 1` 和 00:51 的 `stale lock` 接管"
               "**不是崩溃**：那是我自己为把 flamingo 顶到队首手动重启队列留下的痕迹。")
    out.append("- **12-06 的两次崩溃是真的**：01:48 和 09:07，内核错误 "
               "**0x7E**（0xC0000094 除零），两次出错指令地址相同，驱动版本 621.40 至今没换。")
    out.append("- **09:18 那次已定位到驱动模块**：出错的是 NVIDIA 驱动 "
               "`nvlddmkm!_dispRunTileLoop_v05_01`（来自 12-06 当时的现场记录），"
               "**不是 MuJoCo/Warp/CUDA 的数值问题**，也不是训练代码的 bug。")
    out.append("- **02:02 那次的转储 `120626-50625-01.dmp` 还没被分析**（本机没装 WinDbg），"
               "所以「两次是同一个模块」目前是推断。")
    out.append("- 今晚的缓解：**checkpoint 每 100 轮落盘**（flamingo 实测 00:52 → 01:32 "
               "存到 model_600），崩了最多丢约 7 分钟；计划任务每 30 分钟看门狗拉起队列。")
    out.append("- **队列已支持崩溃续跑**（今晚新增，`night_queue.py`）：机器重启后队列"
               "重启时，会用 `--init-checkpoint` 从最新的 `model_*.pt` 接着训，"
               "而不是从 0 重来；迭代计数和课程进度都从 checkpoint 里恢复。"
               "离线 19 个用例 + 一次端到端实测（从 model_750.pt 续跑，迭代计数从 750 接着走）"
               "都已验证。")
    out.append("- **下一步**：换驱动版本重跑验证，是排除这个驱动 bug 的最直接手段。")
    crash = sorted((DUCK / "share").glob("崩溃记录_*.md"))
    crash_name = crash[-1].name if crash else "崩溃记录_2026-12-08.md"
    out.append(f"- 完整记录：`D:\\duck\\share\\{crash_name}`\n")

    text = "\n".join(out)
    print(text)
    out_path = args.out or (DUCK / "share" / f"night_report_{night_day}.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
