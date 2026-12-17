# Pi0.5 S1：SDK、真机执行与训练/推理对齐

更新日期：2026-11-12。本文对应本目录当前实现，可随 checkpoint 一起交给训练端和部署端。代码入口见文末；变更数据定义或动作格式时，应同步修改代码和本文。

## 1. 当前已验证的模型与执行方式

| 项目 | 当前值 |
| --- | --- |
| checkpoint | `/home/baifuhuang/suheng/pi05_s1_server/pi05_lumo_50k/50000` |
| metadata 配置 | `pi05_s1_joint25`，step 50000 |
| 输入 state | 25 维原生关节状态，默认实测 current |
| 训练动作表示 | 非夹爪维度相对本次观测 state；两个夹爪维度保持绝对值 |
| HTTP 输出 | `absolute_joint25`，`actions.shape = [32,25]`，已还原为绝对目标 |
| 模型内部 | `action_dim=32`，`action_horizon=32`，Pi0.5 |
| 时间约定 | 部署默认动作频率 30 Hz；训练端应核对数据集 manifest 的 fps |
| SDK 接口 | `set_joints_position`，`direct`，`use_wbc=False`，`add_default_torso=False` |

**SDK 收到的是绝对关节目标。不能把训练空间中的 delta 直接下发，也不能对 HTTP 已还原的绝对动作再次累加 state。**

## 2. 一条命令启动

在本项目根目录执行。只采集和推理，不执行动作：

```bash
./run_robot_inference.sh \
  --checkpoint /home/baifuhuang/suheng/pi05_s1_server/pi05_lumo_50k/50000 \
  --seed 11 \
  --prompt "put the zebra into the plate."
```

运行真机执行循环：

```bash
./run_robot_inference.sh \
  --checkpoint /home/baifuhuang/suheng/pi05_s1_server/pi05_lumo_50k/50000 \
  --seed 11 \
  --prompt "put the zebra into the plate." \
  --execute --max-chunks 10 --execute-steps 8 --speed 0.25
```

无动作的循环校验，把上一条的 `--execute` 换成 `--dry-run`。dry-run 不初始化 SDK、不获取控制权，使用 ROS 实测状态，不能证明 SDK 执行已通过。

脚本自动启动 server 并等待就绪。已有相同 checkpoint/device 的服务会被复用；不同模型不会被静默复用。退出时只关闭本次启动的 server。权重直接从 `--checkpoint` 读取，无需下载。

| 参数 | 默认值 | 含义及与训练的关系 |
| --- | --- | --- |
| `--checkpoint` | `./ckpts` 或 `PI05_CHECKPOINT` | 模型目录；权重、metadata、norm stats 必须属于同次训练配置 |
| `--prompt` / `--instruction` | 草莓放篮子指令 | 本次任务文本；训练任务文本来自数据集 task |
| `--seed` | 11 | 每次请求生成初始噪声的种子；循环中每轮沿用该值，观测仍会变化 |
| `--execute` | 关闭 | 启用 SDK 下发；不加时只保存一次推理结果 |
| `--dry-run` | 关闭 | 循环采集、推理、校验动作计划，不控制硬件 |
| `--max-chunks` | 10 | 重新采集和推理的轮数上限，不是任务完成检测 |
| `--execute-steps` | 8 | 每次执行预测的前 N 步，再采集观测；范围 1–32 |
| `--fps` | 30 | 训练动作序列的时间频率，应与训练数据一致 |
| `--speed` | 0.25 | 放慢动作时间尺度，范围 `(0,1]`；不改变目标幅度 |
| `--control-hz` | 250 | SDK 插值下发频率，不是模型推理频率 |
| `--state-type` | joint25 为 current | 仅执行模式下选择 SDK 观测逻辑；改为 desired 前须核对训练 state 来源 |
| `--take-control` | 关闭 | 明确接管其他 SDK 进程的控制权 |
| `--rtc` | 关闭 | 执行当前段时，提前采集并推理下一段，并对未执行前缀施加连续性引导；需要当前 joint25 RTC server |
| `--rtc-lead` | 5 | 当前段剩余 N 步时开始预取；须在 `1..min(execute-steps,32-execute-steps)` 范围 |
| `--rtc-guidance` | 5 | RTC 连续性引导强度上限，范围 `(0,10]`；越大越强调贴近上段剩余目标 |
| `--log-dir` | `action_record/seed{seed}_{instruction}_{时间}_{随机标识}` | 本轮完整日志目录；可指定尚不存在的目录 |
| `--output` | `chunk_seed11.json` | 最新动作结果，文件名不会随 seed 自动变化 |
| `--observation` | `observation_seed11.json` | 最新请求与采集元数据，文件名不会随 seed 自动变化 |

每步基础时长为 `1 / (fps * speed)`，同时按运动速度上限延长。默认 8 步的基础执行时间为 `8 / 30 / 0.25 ≈ 1.07 s`；一轮还包含采集、推理、反馈检查时间。RTC 在当前动作段还剩 `rtc-lead` 步时启动下一次采集和推理；若该工作在动作段结束后仍未完成，client 会等待结果，执行线程继续保持末端命令。它改善段间准备的重叠，不会加速模型的单次去噪。

每次执行在上述目录保存 `run.json`（参数和模型信息）、`observation_NNNN.json`（对应推理的图像、状态与采集时间）、`chunk_NNNN.json`（模型输出和执行状态）、`feedback_NNNN.json`（每段结束后的实测反馈）和 `sdk_commands.jsonl`。后者每行包含 Unix 秒 `wall_time`、本机单调时钟 `monotonic_time`、从 0 开始的 `chunk` 和 SDK 实际下发的 `target`；`chunk: null` 表示第一段开始前的保持指令，段间保持指令归属上一段。target 是插值后的命令，不是实测轨迹；观测与命令可用时间戳关联，RTC 观测可能在上一段执行期间采集。进程异常退出时已经写入的记录仍保留，最后缓冲中的数据可能丢失。`--dry-run` 不下发 SDK 命令，因此不会生成 `sdk_commands.jsonl`。

每轮仍生成 32 步。若已成功预取，则下一段从 `actions[rtc_prefix_steps:rtc_prefix_steps+execute_steps]` 开始执行；前缀是上一段当前时刻以后尚未执行的绝对动作。若推理启动过晚、上一计划已经结束，`rtc_prefix_steps=0`，使用普通推理，不跳过动作。server 把此前缀按当前 state 转成训练的相对动作、夹爪保持绝对值、用该 checkpoint 的 q01/q99 归一化，然后在 Pi0.5 flow-matching 去噪过程中施加 guidance。SDK 仍只收到反归一化并加回当前 state 的绝对关节目标。

本 RTC 是推理时的引导，不改变 checkpoint，也不表示训练时用了 prefix conditioning。它仅由相邻轮次的 client 传递前缀；每次只保留单个 rollout 的进度，server 本身不保存动作历史。

如果执行前发现 RTC 预取观测超过 3 秒，client 会保持当前目标、丢弃预取结果并重新采集和普通推理，然后继续下一轮 RTC。被丢弃的观测保存为 `observation_NNNN_discarded_rtc.json`。重新推理后的观测仍须通过 3 秒检查；若它也过期，执行会停止。

## 3. joint25：训练、HTTP 与 SDK 的维度定义

以下下标从 0 开始，切片采用 Python 的左闭右开规则。训练字段、实时 state、模型输出和 SDK 分组必须保持此顺序。

| 部位 / SDK name | 维数 | state/action 切片 | 原生单位 |
| --- | --- | --- | --- |
| `astribot_chassis` | 3 | `[0:3]` | x、y 为米，yaw 为弧度；不在本桥内变换参考系 |
| `astribot_torso` | 4 | `[3:7]` | 弧度 |
| `astribot_arm_left` | 7 | `[7:14]` | 弧度 |
| `astribot_gripper_left` | 1 | `[14:15]` | SDK 原生 0–100 指令尺度 |
| `astribot_arm_right` | 7 | `[15:22]` | 弧度 |
| `astribot_gripper_right` | 1 | `[22:23]` | SDK 原生 0–100 指令尺度 |
| `astribot_head` | 2 | `[23:25]` | 弧度 |

每个部位内部使用发布者 `position` 数组的原始顺序，不按关节名重新排序。采集文件记录消息中的 `name`，供训练端核对。底盘的坐标原点、yaw 约定也应与采集训练数据时一致。

实测夹爪位置可能略微超出 0–100，例如闭合时为 `-0.032`。输入保留有限的原始测量值，并在元数据中标记；输出夹爪命令裁剪到 0–100。不在本桥内把夹爪换成 0–1、毫米或二值信号，也不反转开合方向。

### 3.1 相对动作与绝对动作

实现位于 [s1_action.py](s1_action.py)。设本次观测为 `s_t`，数据集中的绝对命令序列为 `a[t+k]`：

```python
# 训练输入变换；所有 k 都减去同一个 s_t，而不是减前一步动作。
delta_mask = [True] * 25
delta_mask[14] = delta_mask[22] = False

model_target[k, delta_mask] = a[t+k, delta_mask] - s_t[delta_mask]
model_target[k, [14, 22]] = a[t+k, [14, 22]]

# 推理输出：反归一化之后，还原绝对目标。
absolute[k, delta_mask] = prediction[k, delta_mask] + s_t[delta_mask]
absolute[k, [14, 22]] = prediction[k, [14, 22]]
```

例如某关节观测为 `1.20 rad`，未来目标为 `1.25 rad`，训练目标是 `0.05 rad`；HTTP 最终返回 `1.25 rad`，SDK 也接收 `1.25 rad`。

### 3.2 数据字段与归一化

训练数据读取由 [s1_pi05.py](s1_pi05.py) 的 `S1Mixture` 完成：

| 内容 | 训练读取位置 | 推理对应值 |
| --- | --- | --- |
| state | 每个数据集条目的 `state_key` | 实时 25 维 state |
| 绝对动作序列 | `action_key` | HTTP 输出的 25 维绝对命令 |
| 三路图像 | `image_keys[0:3]` | head、left wrist、right wrist |
| 动作时间间隔 | `1 / entry["fps"]` | `--fps` |
| 任务文本 | 数据集 task；多 task id 时取第一个 | `--prompt` |

**部署默认 joint25 state 是实测 current。训练端须核实 `state_key` 实际存的是 current 还是 desired，不能仅凭字段名认定。** 当前包的 `s1_manifest.json` 是空数据集占位文件，不能据此重跑训练或恢复原始训练数据清单；同步训练时需带上训练端完整 manifest。

变换顺序如下：

```text
训练：绝对 state/action25 → action 转相对（夹爪除外）
    → 分位数归一化 → 模型图像/文本变换及补维 → 模型

推理输入：state25 → 分位数归一化 → 模型图像/文本变换及补维
推理输出：模型 action32 → 反归一化 → 取有效 25 维并加回原始 state
    → 裁剪夹爪 → HTTP 绝对 action25 → SDK
```

使用 `q01/q99` 分位数归一化，而非 mean/std 标准化：

```text
x_norm = 2 * (x - q01) / (q99 - q01 + 1e-6) - 1
```

其中 action 的统计对象须与训练变换后的动作表示一致：非夹爪为相对动作，夹爪为绝对动作。当前 checkpoint 的 stats 数组长度为 32，输入 25 维时取对应前 25 维；模型变换再补到 32 维。不要擅自调整补维与归一化顺序。

joint25 推理最终使用 checkpoint 自带的：

```text
pi05_lumo_50k/50000/assets/local_s1_joint25/norm_stats.json
```

不要用其他实验的同名文件替换。启动日志也可能先打印项目 assets 加载，最终 policy 使用 checkpoint assets。当前 joint25 `/health` 中 `norm_stats: null` 不表示未归一化：该字段目前只显示 Cartesian adapter 的显式 stats 路径。`--norm-stats` 用于 Cartesian 分支，不能作为 joint25 stats 的覆盖入口。

flex RTC 引导读取 `ckpts/pi05_lumo_flex/112088/assets/local_s1_joint25/norm_stats.json`。当前 server health 会报告 `rtc: joint25_guidance_v1`，client 在确认此能力后才允许 `--rtc`。若复用的 server 没有该标记，client 会停止并要求启动更新后的 server。

## 4. 图像、实时状态与时间同步

| 相机 | ROS topic | HTTP key | 模型 key |
| --- | --- | --- | --- |
| 头部 | `/astribot_camera/head_rgbd/color_compress/compressed` | `cam_high` | `base_0_rgb` |
| 左腕 | `/astribot_camera/left_wrist_rgbd/color_compress/compressed` | `cam_left_wrist` | `left_wrist_0_rgb` |
| 右腕 | `/astribot_camera/right_wrist_rgbd/color_compress/compressed` | `cam_right_wrist` | `right_wrist_0_rgb` |

ROS 桥传输 JPEG/PNG 的 base64，server 解码成 RGB。训练适配器输入为 CHW：float 图像按 `[0,1]` 还原 uint8；uint8 不再乘 255。两端最终使用同样的模型变换，保持比例并补边至 `224×224`。不要交换左右腕、把 BGR 当 RGB，或在一端额外旋转/裁剪图像。

joint25 状态来自七个 `/{SDK name}/joint_space_states` 的 `position`；桥按发布者定义动态生成消息类，不依赖 SDK 初始化。默认等待所有流最多 20 s，最近消息接收年龄不超过 1 s，接收时刻跨度不超过 0.25 s。执行前还拒绝采集时刻距当前超过 3 s 的结果。

这些检查基于本机接收时间，**不是硬件同步**。header stamp、接收年龄和各部位关节名保存在 capture 元数据。当前实现也没有复用原 `astribot_eval` 的相机延迟补偿或状态时间窗匹配；若训练依赖精确对齐，应同步处理这一差异。

## 5. SDK 初始化和实际下发

模型服务运行在项目 `.venv`；ROS/SDK 桥运行在系统 Python。默认环境如下：

```bash
export ROS_MASTER_URI=http://192.168.0.10:11311
export ROS_IP=192.168.0.20
export PI05_SDK_ROOT=/home/baifuhuang/ref/astribot_sdk_ros1
```

`run_robot_sdk.sh` source ROS Noetic 与 SDK `env.sh`，设置 `ROBOT_TYPE=S1`，然后启动 `robot_rollout.py`。`ROS_IP` 应为机器人能访问的本机地址；启动脚本清除 `ROS_HOSTNAME`。可用 `ROS_PYTHON`、`PI05_PYTHON` 覆盖对应解释器。

SDK 初始化调用：

```python
robot = Astribot(freq=250, high_control_rights=take_control)
```

这不是纯观测连接：取得控制权时 SDK 会 restart，并用当前位置初始化 desired。client 在构造前检查 `/astribot/control_rights` 的持有者；存在其他持有者时，只有显式 `--take-control` 才接管。

joint25 下发与维度表完全相同：

```python
names = [
    "astribot_chassis", "astribot_torso",
    "astribot_arm_left", "astribot_gripper_left",
    "astribot_arm_right", "astribot_gripper_right", "astribot_head",
]
position = [target[0:3], target[3:7], target[7:14], target[14:15],
            target[15:22], target[22:23], target[23:25]]
robot.set_joints_position(
    names, [list(values) for values in position],
    control_way="direct", use_wbc=False, add_default_torso=False,
)
```

传入的是在 SDK 限位内的目标。当前实现先检查是否超出限位容差 0.05 原生单位，容差内再裁剪至 SDK 限位；因此保存的模型预测与实际下发值可能在限位附近略有不同。

模型输出点之间做线性插值，由独立线程持续下发；主线程采集和 HTTP 推理时保持上一目标。当前 joint25 计划限速为：底盘 xy `0.1 * speed m/s`，其他非夹爪维度 `0.8 * speed rad/s`，夹爪 `40 * speed` 原生单位/s。这些是部署端插值上限，不是模型训练超参数。非夹爪动作前缀偏离当前命令超过 0.5 原生单位时拒绝执行。

## 6. 反馈、停止与可复现记录

| 项目 | 当前实现 |
| --- | --- |
| 消息中断 | 任一关节流接收超过 1 s 未更新，停止 |
| 控制权丢失 | 停止 |
| 持续跟踪误差 | 约 20 Hz 检查；位置误差 >0.04 m 或角度误差 >0.3 rad 持续超过 0.5 s，停止 |
| 每段结束检查 | 等待 0.3 s 并采集实测反馈；位置误差 >0.008 m 或角度误差 >0.12 rad，失败并停止 |
| 夹爪误差 | 记录，不因接触物体导致未到位而单独判失败 |
| 退出 | Ctrl+C、SIGTERM、异常和达到轮数上限均请求 SDK `stop_robot()` |

joint25 的位置误差指标是底盘 xy 最大绝对误差，角度指标是其余非夹爪维度的最大绝对误差。Cartesian29 则检查各姿态块的平移范数和旋转角误差。以上阈值目前写在代码里，没有 CLI 覆盖入口；通过阈值检查不等于零误差。

每轮保存：

| 文件 | 内容 |
| --- | --- |
| `observation_0000.json` | 完整 request：图像、state、prompt、seed，以及 capture 元数据 |
| `chunk_0000.json` | 32 步模型输出、checkpoint、耗时、执行步数、执行状态和误差 |
| `feedback_0000.json` | 执行后的实测状态、capture 元数据和跟踪误差 |
| `execution_check.json` | Cartesian 分支的初始 SDK 求解检查 |

`executed=true` 与 `execution.status=completed` 表示指定前缀下发及反馈检查通过，**不表示完整 32 步都执行，也不表示抓放任务成功**。失败的动作段记录 `status=failed` 和 error。SDK 返回 `None` 本身不作为成功证据。

2026-11-12 使用当前新权重完成了两轮、每轮两步、`speed=0.1` 的真机测试；两轮推理约 444/187 ms，关节最大反馈误差约 0.0226/0.0180 rad，没有 WBC 报错，测试后请求 SDK 停止。完整证据在 [rollouts/zebra_joint25_verified](rollouts/zebra_joint25_verified)。这是短程接口闭环验证，尚未验证斑马放盘任务成功。

## 7. 兼容 Cartesian29 时的区别

旧的 `pi_05_arrange_flowers_baseline_ep600/16800` 是 Cartesian29，不能套用新权重的 joint25 契约。

| 项目 | joint25 | Cartesian29 |
| --- | --- | --- |
| 有效维数 | 25 | 29 |
| 排列 | 底盘、腰、左臂、左夹爪、右臂、右夹爪、头 | 腰9、左臂9、左夹爪1、右臂9、右夹爪1 |
| 夹爪索引 | 14、22 | 18、28 |
| 旋转表示 | 关节弧度 | 旋转矩阵前两行组成的 6D SO3 |
| 输出恢复 | 非夹爪 delta 加回 state | xyz 加回 state，`R_abs = R_delta @ R_state` |
| SDK | `set_joints_position`，WBC=False | `set_different_type_command`，WBC=True |
| 默认执行观测 | current | desired/WBC |
| 验证状态 | 已通过新权重短程真机闭环 | 曾报 `wbc_1st failed`，未通过完整执行验证 |

笛卡尔参考链路为 `vla_server` 的动作后处理和配套 `astribot_eval` 的执行代码：

```text
/home/baifuhuang/vla_server/src/models/vla/pi05/processor_pi05.py
/home/baifuhuang/vla_server/src/utils/state_action_transform.py
/home/baifuhuang/bys_projects/astribot_eval/script/base/astribot_control_base.py
```

SO3 转为 xyzw 四元数后，SDK 命令顺序为 torso、left arm、left gripper、right arm、right gripper、head、chassis，对应维数 `[7,7,1,7,1,2,3]` 和类型 `[cartesian,cartesian,joints,cartesian,joints,joints,joints]`。head/chassis 保持初始 desired 值。

初始姿态及 desired 模式取 `get_desired_wbc_pose()`。原 client 的 current 模式也是混合状态：torso 取 `get_desired_cartesian_pose()`，双臂和夹爪取 current。本项目执行分支按此对齐；纯 ROS 单次推理/dry-run 则使用实测末端状态，需区分。

该旧模型使用其训练时原始 Cartesian norm stats，通过 `checkpoint_profile.py` 寻找或由 `--norm-stats FILE` 指定。当前没有启用自建逆解，也没有修改机器人限位来绕过 WBC 失败。

## 8. 训练与部署一起交付的内容

每次交付新 checkpoint，应一并保留以下信息，以便复现实验：

1. `model.safetensors`、`metadata.pt`、对应 `assets/.../norm_stats.json`；推理不需要 `optimizer.pt`。
2. 训练使用的完整 manifest：数据路径/版本、state_key、action_key、image_keys、各数据集 fps 和任务文本来源。
3. state 是 current/desired、关节顺序和原生单位；动作相对/绝对定义、delta mask、有效维数、模型补维数及 horizon。
4. 图像通道、相机映射、resize/crop、状态与图像的时间对齐方式。
5. SDK 版本/路径、机器人配置，以及部署时的 fps、speed、control-hz、execute-steps、seed、prompt 和实测日志。

修改 action horizon、模型内部 action_dim、有效维数或图像/归一化规则，需要同步修改 server/client 校验与适配器；只替换权重路径不能自动支持任意新模型结构。目前 profile 检测只覆盖已实现的两种表示，不是通用的模型兼容性验证。

## 9. 本项目代码入口

| 文件 | 作用 |
| --- | --- |
| [run_robot_inference.sh](run_robot_inference.sh) | 单命令入口、server 生命周期、启动选项 |
| [run_robot_sdk.sh](run_robot_sdk.sh) | ROS/SDK 环境与系统 Python 启动 |
| [robot_observation.py](robot_observation.py) | 只读相机/状态采集 |
| [infer_client.py](infer_client.py) | 本地文件或实时 ROS 的单次推理 |
| [serve_pi05_s1.py](serve_pi05_s1.py) | HTTP health/infer、seed 噪声、输出绝对动作 |
| [checkpoint_profile.py](checkpoint_profile.py) | checkpoint 表示检测与 Cartesian policy 适配 |
| [s1_action.py](s1_action.py) | joint25 维度、夹爪索引、训练相对动作与推理绝对恢复 |
| [openpi/src/openpi/models_pytorch/pi0_pytorch.py](openpi/src/openpi/models_pytorch/pi0_pytorch.py) | Pi0.5 去噪循环中的 RTC action-prefix guidance |
| [s1_pi05.py](s1_pi05.py) | 训练数据读取、图像映射、归一化与模型配置 |
| [robot_rollout.py](robot_rollout.py) | 状态选择、插值、SDK 下发、反馈与停止 |
| [robot_geometry.py](robot_geometry.py) | SO3/四元数转换与笛卡尔绝对动作恢复 |
| [test_robot_execution.py](test_robot_execution.py) | 离线 SDK 映射与执行逻辑测试，使用 fake robot |

```bash
/usr/bin/python3 -m unittest test_robot_execution -v
```

该命令是离线测试，不会操作机器人。日常启动和环境迁移说明见 [README.md](README.md)。
