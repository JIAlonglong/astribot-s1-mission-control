# π0.5 积木放到杯旁试跑

在 Astribot S1 真机主机的终端执行。把两个积木并排放在空杯前方，从机器人头相机视角在杯子左侧留出落点，并留出复位所需的空间。现场人员根据积木是否到位、夹爪是否松开、杯与另一块积木是否留在原位判定成败。

> **夹爪极性约定**：Astribot S1 SDK 原生夹爪单位为 **`0 = 张开`、`100 = 闭合`**（已按同事实机代码 `cvap/s1_robot.py` 与 `h36be65m` 右腕图像核对）。

## 快速命令

只读检查三路相机与 7 组关节 ROS 流（不加载模型、不初始化 SDK）：

```bash
cd /home/baifuhuang/jialong
bash run.sh check
```

只读检查相机、实测关节状态、起始位差值、π0.5 推理与规划校验（不初始化 SDK、不移动机器人）：

```bash
bash run.sh --dry-run
bash run.sh --dry-run --purple --record-video
bash run.sh --dry-run --pickup-only
```

启动真机试跑（默认使用实机验证过的 `pi05_lumo_flex/112088` 与指令 `"put the purple block into the cup."`，**默认 50 秒截止、完全锁定底盘 + 腰部(躯干) + 头部、启动/结束自动回初始位、实时采集 30 Hz LeRobot v2.1 训练数据到 `/home/baifuhuang/jialong/collected_episodes`、并对终帧自动做 VLM/视觉成败判定**，同时保留三路拼接录像 `cameras.mp4`、连续实测 `measured_states.jsonl`、`events.jsonl` 与 `final_feedback.json`；如需小幅限幅或放开腰部，可显式传 `--clamp-torso` 或 `--unlock-torso`）：

```bash
# 默认：50 秒抓起紫色积木放入水杯 + 实时采集训练数据 + 自动成败判定 + 自动回初始位
bash run.sh --execute --record-bag

# 指定自定义数据采集目录 / VLM 接口（OpenAI 兼容，如本地 vLLM / Ollama / 云端 VLM）
bash run.sh --execute --duration 50 \
  --dataset-dir /home/baifuhuang/jialong/collected_episodes \
  --judge auto \
  --vlm-url http://127.0.0.1:8000/v1 --vlm-model Qwen2.5-VL-7B-Instruct

# 单块紫色积木抓起检查 / 放到杯子左侧
bash run.sh --execute --pickup-only --record-bag
bash run.sh --execute --purple --record-bag
```

读取并回放已采集的动作数据（自动校验 Parquet + 3 路 H.264 视频帧数，真机回放结束后生成 `replay_comparison.png` 轨迹对比图并平滑回初始位）：

```bash
# 仅读取并校验第 0 条 episode 的 parquet 动作与视频完整性（不动机器人）
bash run.sh replay 0 --dry-run

# 真机读取并回放第 0 条 episode（支持传整数编号、.parquet 路径或 runs/pi05-cup-trial-* 目录）
bash run.sh replay 0 --execute --speed 1.0
bash run.sh replay /home/baifuhuang/jialong/collected_episodes/data/chunk-000/episode_000000.parquet --execute --speed 0.8
```

对任意已运行回合或已采集 episode 单独重跑自动判定或人工覆盖标注（**人工标签始终覆盖自动判定**，并自动同步更新 `collected_episodes/meta/episode_records.jsonl` 与 `s1_manifest.json`）：

```bash
# 重新对终帧执行 VLM / 本地视觉判定
bash run.sh judge 0 --mode auto
bash run.sh judge runs/pi05-cup-trial-XXXXXXXX --mode heuristic

# 人工判定（支持传 runs 目录或 episode 编号）
bash run.sh label 0 --success true --arm left --notes "50秒内稳定放入水杯"
bash run.sh label runs/pi05-cup-trial-XXXXXXXX --success false --takeover false --notes "未入杯"
```

VR 遥操时在本机同步录制 30 Hz LeRobot v2.1 示教数据（**纯只读监听 ROS 流，不抢 VR 控制权**，自动写入 `control_mode_labels=1`、3 路 H.264 视频与 `s1_manifest.json`）：

```bash
# 交互式连续录制（按回车开始，做完按回车停止，按 y/n/d 选择保存为成功/失败/丢弃，输入 q 退出）
bash run.sh record-teleop \
  --dataset-dir /home/baifuhuang/jialong/teleop_episodes \
  --prompt "put the purple block into the cup."

# 录完后可立刻读取并在真机回放验证
bash run.sh replay 0 --dataset-dir /home/baifuhuang/jialong/teleop_episodes --dry-run
bash run.sh replay 0 --dataset-dir /home/baifuhuang/jialong/teleop_episodes --execute --speed 1.0
```

独立复位与专用停止脚本（参考同事 `astribot_eval/stop.sh`、`astribot_atlas/stop.sh` 与 `999-stop_robot.py`）：

```bash
# 随时单独回到标准抓放起始位 / SDK 默认 home
bash run.sh reset
bash run.sh home

# 专用停止脚本：停止当前试跑并清理残留进程
bash stop.sh
# 停止并顺带关闭常驻推理服务 / 显式调用 SDK stop_robot()
bash stop.sh --all
bash stop.sh --sdk-stop
# 停止后平滑回到初始位或 SDK home
bash stop.sh --reset
bash stop.sh --home
```

常用部署参数覆盖（无需改代码）：

```bash
# 切换权重、起始位、速度、时长或自定义指令
bash run.sh --execute \
  --checkpoint /home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_flex/112088 \
  --prompt "Pick up the purple block." \
  --init-pose /home/baifuhuang/jialong/runs/cup_start_pose.json \
  --speed 0.6 --execute-steps 25 --gripper-rate 200 --duration 30 --record-bag

# 跳过复位直接从当前位姿开始
bash run.sh --execute --purple --no-reset

# 捕获并保存当前工位 25 维实测关节位姿为可复用起始位（只读，不动机器人）
bash run.sh save-pose /home/baifuhuang/jialong/runs/cup_start_pose.json --note "cup workstation"

# 连续多轮试跑时启用常驻本机推理服务（省去每轮 ~10 秒权重加载）
bash run.sh server start
bash run.sh --execute --purple
bash run.sh server stop
```

在另一个终端停止当前试跑，或在试跑终端按 `Ctrl+C`：

```bash
bash /home/baifuhuang/jialong/stop.sh
```

试跑结束后，将现场人工判定结果直接关联写入同一回合的 `session_result.json`：

```bash
bash run.sh label runs/pi05-cup-trial-XXXXXXXX \
  --success true \
  --takeover false \
  --arm right \
  --prop-layout "紫色积木在头相机中下部完整可见，空杯在右侧" \
  --notes "单块稳定抓起并放到杯左"
```

## 单块抓起检查

现场可先移走橙色积木和杯子，只摆紫色积木。先用 `bash run.sh check` 或 `bash view.sh live right` 确认紫色积木在头相机和至少一路腕相机里完整可见，积木四周留出画面余量和夹爪空间。若需要新的杯旁工位起始位，先手工摆好机器人姿态并用 `bash run.sh save-pose ...` 记录，再用 `--init-pose` 复用。

```bash
cd /home/baifuhuang/jialong
bash run.sh --dry-run --pickup-only
bash view.sh report /path/to/dry-run-directory
# 现场操作员确认区域清空后执行：
bash run.sh --execute --pickup-only --record-bag
bash view.sh align /path/to/trial-directory
```

## 起始位置与执行设置（2026-11-30 修订）

对照同事 `cvap/s1_robot.py`、`suheng/pi05_s1_server/run_robot_inference.sh` 与 `Music/astribot_atlas` 后，已修复以下导致真机抓取失败的关键部署问题：

1. **修复过期 RTC 导致夹爪反复重张的锯齿故障**：在 `h36be65m` 中，`prefetch_rtc` 因夹爪限速和子进程采集开销在块末提前 ~2.5 秒采样，模型看到仍是张开状态的夹爪（`7.8/13.1/16.8`），却在上一块闭合到 `38/44/75` 后接续执行，导致每块开头把夹爪重新拉回 `0`（张开）。新版默认使用**同步块执行（`--no-rtc`）**；若显式传入 `--rtc`，则按剩余时间（`--rtc-lead-s 0.55`）触发、收紧过期阈值（`--rtc-max-age 1.5`）并校验夹爪状态漂移，避免陈旧预取生效。
2. **修复夹爪限速拖慢双臂的问题**：原部署写死夹爪速率 `40 * speed`（`0.6×` 下仅 `24` 单位/秒），导致单次闭爪把双臂共享插值时间拉长 `3.75` 秒。新版默认 `--gripper-rate 200`（`0.6×` 下 `120` 单位/秒，0→100 约 `0.83` 秒），不再拖垮双臂节拍。
3. **进程内常驻 ROS 订阅取代每块起子进程**：参考 `cvap/s1_robot.py` 的 `RosStreams`，单进程内完成起始位复位与 rollout（避免两次 `Astribot()` 重启和每块 ~0.9 秒子进程观测/反馈停顿），并对 `genpy.dynamic` 动态消息生成加锁防多线程竞争；同步支持可选 `--cam-delay`（如 `0.168` 秒）相机延迟对齐。
4. **250 Hz 控制线程内硬执行单调时钟截止与接管检测**：整回合 `--duration`（默认 30 秒，复位后起算）直接接入 250 Hz 控制线程，到点立即停止下发新目标并调用 `stop_robot()`，同步记录 `control_rights` 丢失（人工接管）、最后一条指令时间戳与停机后实测反馈。
- 起始位置默认采用 [configs/init_pose_lumo_flex.json](configs/init_pose_lumo_flex.json)（来自同事 `suheng/pi05_s1_server/init.sh`，与 `pi05_lumo_flex/112088` 训练分布匹配且头部 `0.8757 rad` 不顶硬件限位）；仍可通过 `--init-pose /home/baifuhuang/bys_projects/initial_poses/pnp.parquet` 或任意 `.parquet/.hdf5/.npy/.json` 切换。

## 查看结果与 RQT

每次在 `/home/baifuhuang/jialong/runs/pi05-cup-trial-*` 建独立目录：

- `cameras.mp4` / `camera_frames.jsonl`：三路相机拼接录像与时间戳（execute 默认录制）。
- `rollout/sdk_commands.jsonl` 与 `rollout/measured_states.jsonl`：250 Hz 下发目标与 ~30 Hz 连续实测关节状态。
- `rollout/events.jsonl`、`rollout/final_feedback.json`、`rollout/episode_summary.json`：生命周期/接管/截止事件与停机后实测反馈。
- `session_result.json`：回合终止原因、参数、录像路径与人工标签（通过 `bash run.sh label ...` 关联）。

RQT 与离线轨迹对齐命令保持不变：

```bash
bash /home/baifuhuang/jialong/view.sh live right
bash /home/baifuhuang/jialong/view.sh ee right
bash /home/baifuhuang/jialong/view.sh report /path/to/trial-directory
bash /home/baifuhuang/jialong/view.sh align /path/to/trial-directory
```
