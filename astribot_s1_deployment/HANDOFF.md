# π0.5 S1 真机实验交接

更新于 2026-11-29。工作目录为 `/home/baifuhuang/jialong`。现场是一台 Astribot S1 双臂机器人，现有道具是紫色长积木、橙色方块和一个空水杯。用户在现场运行启动和停止命令，按录像判定每次回合成败。当前优先解决真机抓取，VR 示范设备在此前试跑时需要充电。[现场试跑文档](PI05_CUP_TRIAL.md) · [实验方案](PI05_REAL_ROBOT_LOW_DEMO_PLAN.md) · [开发日志](DEVELOPMENT.md)

## 接手目标

1. 先让机器人抓起现场指定的那块积木，再验收放到杯边并松爪。当前现场目标是紫色积木，启动脚本的英文指令要求抓「左边的积木」并放到杯子左侧，未指定颜色。可用单块积木做接口检查。记录道具摆放、参考初始姿态、使用的手臂和相机里的目标位置。[启动脚本配置](scripts/pi05_cup_session.py)
2. 通过本机 SDK 完成视觉输入、推理、动作执行和停止。用户继续用现有 `run.sh` 和 `stop.sh`。验收时同时交付可复现的只读检查命令、RQT 或录像、下发轨迹和实测反馈。清楚标出实际运行过的检查。
3. 每回合按现场约定的时间结束。当前工程试跑从 SDK 执行进程启动计 30 秒，到点请求停止，用户随后判断成功、失败或不确定。正式采集需要命令线程截止、接管事件、完整录像及日志落盘，并将人工标签关联到同一回合。
4. 抓取流程可复现后，用现场 VR 采少量示范得到少示范底座 B。用 B 完成固定预算的自主尝试。首阶段 RFT 用人工确认成功、全程无接管、记录完整的真实执行动作混合原示范。保留从 B 出发、训练预算相同的纯示范继续训练组 E。当前可用的本任务示范和合格自主成功轨迹均为 0。[B/E/R 实验与数据合约](PI05_REAL_ROBOT_LOW_DEMO_PLAN.md)

## 现场问题和已核实的事实

- π0.5 服务、SDK 下发、关节反馈和试跑的进程超时已经过真机验证。首轮沿用了早期的 8 步执行设置，并设了 0.1 倍速度。那轮大量预测目标在重新规划时被舍弃，夹爪几乎没张开。后续依据同事实机日志改成每块 25 步，当前速度为 0.6 倍。[首轮下发与预测图](runs/pi05-cup-trial-6vd80glh/prefix-diagnostic.png) · [现有会话实现](scripts/pi05_cup_session.py)
- 第二轮在 0.5 倍速度时，每段动作完成后还有约 1.2 秒的维持时间，包含 0.3 秒稳定等待和三相机反馈采集。后几段里右夹爪限速拉长了双臂共用的插值时间。第 4 段用了 5.41 秒，其中 3.75 秒来自右夹爪使计划延长。加速到 0.6 倍后已经再次真机试跑。[计时复核](DEVELOPMENT.md#真机动作耗时与速度调整)
- 最近一轮 `runs/pi05-cup-trial-h36be65m` 用当前设置完成 5 段，第 6 段到点截断。右夹爪实测最高约 75.6，左夹爪始终低于 1。第 6 段右夹爪目标从约 75.6 降到 62.6，计划后续的闭合动作未下发。右腕画面里橙色方块在右夹爪附近，紫色积木在画面边缘。头相机里两块积木都靠近下沿。现场反馈没夹到积木，末端是否对准目标仍需验证。[三路相机画面](runs/pi05-cup-trial-h36be65m/observations-overview.jpg) · [执行日志](runs/pi05-cup-trial-h36be65m/rollout.log) · [对照数据](runs/pi05-cup-trial-h36be65m/rollout-alignment.json) · [会话结果](runs/pi05-cup-trial-h36be65m/session_result.json)
- 当前起始位来自 `/home/baifuhuang/bys_projects/initial_poses/pnp.parquet` 第 0 行的抓放关节命令，复位保持底盘。它是借用的旧参考，杯旁工位尚无配套示范起始位。当前两套 joint25 权重的原始训练清单在训练机，本机只有空的部署清单。动作或选目标失败的单次观察只能用于排查这次任务。[当前起始位记录](runs/pi05-cup-trial-h36be65m/start_pose.json) · [本机训练清单](/home/baifuhuang/suheng/pi05_s1_server/s1_manifest.json)

## 权重对照

| 权重路径 | 接手时的证据 |
| --- | --- |
| `/home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_50k/50000` | 当前试跑使用的 S1 joint25 权重。真机完成观测、推理及动作下发。历史入盘画面离线能产生明显开爪，杯旁真机未夹到指定积木。[同帧对照](runs/pi05-cup-trial-h36be65m/checkpoint-comparison.json) |
| `/home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_flex/112088` | 同一 SDK 动作接口。最近一轮的 6 帧分别用原指令回放，前 25 步两夹爪的最高目标低于 2.5。历史入盘帧上能明显张爪。[同帧对照](runs/pi05-cup-trial-h36be65m/checkpoint-comparison.json) |
| `/mnt/nfs_share/checkpoints/pi05_pnp/checkpoint-100000` | 使用发布包的分字段归一化跑通。现场只读新帧上右夹爪先开后闭，两手最大移动均不到 2 cm。第一版兼容处理器统一用了一个归一化模式，已换用支持分别归一化的发布处理器重测。[复现代码](runs/pi05-cup-trial-h36be65m/replay_pnp.py) · [预测](runs/pi05-cup-trial-h36be65m/pi05_pnp-comparison.json) |
| `/mnt/nfs_share/checkpoints/pi05_pnp_t1` | 推理跑通，保存的处理器将指定颜色等输入统一成 `Pick things.`。两条指令得到相同动作。[预测](runs/pi05-cup-trial-h36be65m/pi05_pnp_t1-comparison.json) |
| `/mnt/nfs_share/geekliu/pi05bbox3d_dual_hand_release_20261008/checkpoint-200000` | 发布包在本机跑通。框选紫色与黄色给出不同动作。紫色框紧贴画面边缘，两手预测只移动约 3–4 cm。若继续做指定颜色抓取，这是可检验的候选。完整闭环和准确抓取待验证。[发布说明](/mnt/nfs_share/geekliu/pi05bbox3d_dual_hand_release_20261008/README.md) · [目标框](runs/pi05-cup-trial-h36be65m/targets-for-bbox-replay.png) · [预测](runs/pi05-cup-trial-h36be65m/pi05bbox3d-comparison.json) |

现有入口按 25 维绝对关节目标执行。共享盘三套抓放候选的发布管线输出 `32×34` 绝对目标，含双臂末端、躯干、夹爪和头部，底盘三维沿用输入。只读验证了前 29 维的规划接口。接入真机需核对基座与 TCP 定义、旋转格式、夹爪单位、头部动作、机器人可达性和 SDK 跟踪。Pi05BBox3D 还需要在原始头相机图上提供归一化目标框。抓放权重在 RTX 4070 SUPER 和 `vla_serv` 环境上推理通过，joint25 用部署目录的 `.venv`。[只读笛卡尔观测](runs/pi05-cup-trial-h36be65m/alternate-cartesian-observation.json) · [SDK 接口说明](/home/baifuhuang/suheng/pi05_s1_server/SDK_REAL_ROBOT_GUIDE.md)

## 首个交付

接手 agent `s1_takeover` 负责这项诊断及后续本地验证。新的运行、证据或改动写入 `DEVELOPMENT.md`。

接手后的首项检查已完成。用同一回合的 6 条记录保留相机图像、关节状态、随机种子和 RTC 引导，原指令的动作逐元素复现。只把指令改成「橙色积木」时，右手预测轨迹更接近原指令。改成「紫色积木」时，后 5 段的右夹爪最高目标均低于原指令。最后一帧右腕相机里，橙色积木仍在两爪间隙左侧，紫色积木被画面左缘裁切。回放提供了目标选择和夹爪对准两条排查线索，具体失败原因仍待现场验证。接手后的 `bash run.sh --dry-run` 已完成。[回放脚本](scripts/replay_s1_target_prompts.py) · [逐段预测](runs/pi05-cup-trial-h36be65m/target-prompt-replay.json) · [相机记录](runs/pi05-cup-trial-h36be65m/observations-overview.jpg) · [只读检查](runs/pi05-cup-trial-0cwk5w9f/session_result.json)

接手 Agent 也把三路相机帧、预测、实际下发和回合反馈对齐到同一张图。下发的末端轨迹由关节目标和机器人模型计算，实测反馈以记录中的离散采样呈现。下一次现场试跑先确认目标在相机里完整可见，再用同一份对照图检查是否对准。根据抓取结果决定是否接入带目标框的权重。现场操作员负责启动和判定成败。[轨迹对照图](runs/pi05-cup-trial-h36be65m/rollout-alignment.png) · [对照数据](runs/pi05-cup-trial-h36be65m/rollout-alignment.json)

另备有单块抓起检查 `bash run.sh --execute --pickup-only`。相机读取、推理与动作规划已通过 `bash run.sh --dry-run --pickup-only` 验证。现场移走杯子和橙色积木后，只检查紫色积木能否离开桌面并随手移动。实际抓起待现场确认。[单块抓起操作说明](PI05_CUP_TRIAL.md#单块抓起检查) · [只读日志](runs/pi05-cup-trial-09ir7xfp/rollout.log)

```bash
cd /home/baifuhuang/jialong
bash run.sh --dry-run
bash view.sh report runs/pi05-cup-trial-h36be65m
bash view.sh align runs/pi05-cup-trial-h36be65m
bash view.sh live right
```

现场试跑由用户在同一目录执行 `bash run.sh --execute`，需要提前结束时执行 `bash stop.sh`。每次日志保存至独立的 `runs/pi05-cup-trial-*`。试跑流程已通过部署环境的只读测试和 SDK 替身超时测试，`jialong` Conda 环境的 14 项测试通过。后续实际操作写入开发日志。[现场启动、停止与 RQT](PI05_CUP_TRIAL.md) · [工程验证](DEVELOPMENT.md#按同事实机记录更新试跑设置)
