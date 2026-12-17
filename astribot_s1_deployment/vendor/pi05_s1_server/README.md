# S1 Pi0.5 真机推理与执行

一条命令启动本地模型服务、采集真机图像和状态并推理；添加 `--execute` 后，循环执行“采集 → 推理 → SDK 下发 → 实测反馈校验”。无需另开终端启动 server，也不会下载权重。

训练和推理两端共用的接口说明见 **[SDK、真机执行与训练/推理对齐文档](SDK_REAL_ROBOT_GUIDE.md)**，包括关节维度、delta/absolute、归一化、SDK 调用、时间约定和实测日志。

## 当前新权重

`pi05_lumo_50k/50000` 的 metadata 确认为 `pi05_s1_joint25`。它输入 25 维关节状态，输出 `[32,25]` **绝对关节目标**，通过 SDK `set_joints_position(..., control_way="direct", use_wbc=False, add_default_torso=False)` 执行。

只采集和推理，保存结果：

```bash
./run_robot_inference.sh \
  --checkpoint /home/baifuhuang/suheng/pi05_s1_server/pi05_lumo_50k/50000 \
  --seed 11 \
  --prompt "put the zebra into the plate."
```

启动真机执行循环：

```bash
./run_robot_inference.sh \
  --checkpoint /home/baifuhuang/suheng/pi05_s1_server/pi05_lumo_50k/50000 \
  --seed 11 \
  --instruction "put the zebra into the plate." \
  --execute --max-chunks 10 --execute-steps 8 --speed 0.25
```

执行期间异步采集和推理下一段，并用 RTC 连续性引导衔接上一段未执行动作：

```bash
./run_robot_inference.sh \
  --checkpoint /home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_flex/112088 \
  --seed 11 \
  --prompt "put the yellow block into the plate." \
  --execute --max-chunks 30 --execute-steps 25 --speed 0.6 \
  --rtc --rtc-lead 5 --rtc-guidance 5
```

RTC 目前只支持 joint25 和本项目更新后的 server。Cartesian29 不支持。详细行为和训练/推理对齐说明见 [SDK_REAL_ROBOT_GUIDE.md](SDK_REAL_ROBOT_GUIDE.md)。

`--instruction` 与 `--prompt` 等价。每轮预测 32 步，默认执行前 8 步再采集新观测，最多 10 轮；不是任务完成检测。`--speed` 调整时间尺度，默认 0.25，同时按速度限制延长插值时间。模型动作频率默认 30 Hz，SDK 下发频率默认 250 Hz。Ctrl+C、异常和轮数结束均调用 SDK stop。

如果另一 SDK 进程持有控制权，脚本会报告持有者。`--take-control` 用于明确接管；SDK 接管会停止原控制器。执行结束不会自动恢复原控制器。

无动作的循环校验：

```bash
./run_robot_inference.sh \
  --checkpoint /home/baifuhuang/suheng/pi05_s1_server/pi05_lumo_50k/50000 \
  --prompt "put the zebra into the plate." --seed 11 \
  --dry-run --max-chunks 2 --execute-steps 8
```

`--dry-run` 使用实测 ROS 状态，不初始化机器人 SDK，不接管控制权；它验证采集、推理、维度及插值计划，不代表真机已执行或 SDK 求解通过。

## 状态和动作格式

服务读取 checkpoint 的 metadata，区分 joint25 和 Cartesian29。`GET /health` 返回 `checkpoint`、`device`、`action_space`、`state_dim` 和笛卡尔模型的 `norm_stats`。客户端以此选择采集格式，推理结果再次核对 checkpoint 与 action_space。

joint25 的顺序为：

| 部位 | 维数 | 下标 |
| --- | --- | --- |
| chassis | 3 | 0–2 |
| torso | 4 | 3–6 |
| left arm | 7 | 7–13 |
| left gripper | 1 | 14 |
| right arm | 7 | 15–21 |
| right gripper | 1 | 22 |
| head | 2 | 23–24 |

使用 S1 原生关节单位。实测夹爪值可略微超出 0–100，保留原始反馈；下发夹爪目标裁剪到 0–100，关节目标检查 SDK 限位。每段结束保存反馈误差，夹爪碰到物体造成的位置误差仅记录。

先前使用的 `pi_05_arrange_flowers_baseline_ep600/16800` 是 **Cartesian29 模型**，不能套用 joint25 的输入、归一化或执行接口。它的顺序为 `[torso9,left_arm9,left_gripper1,right_arm9,right_gripper1]`，每个 9 维姿态为 xyz 加旋转矩阵前两行，内部补到 32 维。必须使用训练时原始 32 维归一化文件（当前位于该 checkpoint 父目录的 `norm_stats.json`）；可通过 `--norm-stats FILE` 指定。恢复绝对动作的顺序是 `R_abs = R_delta @ R_state`，xyz 加回输入状态。

笛卡尔执行按 `vla_server` 文档所指向的配套 `astribot_eval` 实现对齐：

- SO3 转 xyzw 四元数，补入保持的 head2、chassis3，构成 `[7,7,1,7,1,2,3]`。
- `set_different_type_command` 的部位顺序为 torso、left arm、left gripper、right arm、right gripper、head、chassis，`use_wbc=True`。
- 初始保持姿态来自 `get_desired_wbc_pose()`；默认模型观测为 desired/WBC 状态。`--state-type current` 对齐原 client 的混合规则：腰部 desired，双臂和夹爪 current。
- 启动前使用 SDK 逆解查询验证保持姿态；求解失败立即退出。当前机器在笛卡尔路径曾报告 `wbc_1st failed`，未通过完整执行验证。没有启用自建逆解或通过放宽限位绕过问题。

对应参考文件：`/home/baifuhuang/vla_server/src/models/vla/pi05/processor_pi05.py` 的 `post_process`、`src/utils/state_action_transform.py` 的 `restore_transforms`，以及 `/home/baifuhuang/bys_projects/astribot_eval/script/base/astribot_control_base.py`。

## 连接与日志

默认 ROS1 网络：

```bash
export ROS_MASTER_URI=http://192.168.0.10:11311
export ROS_IP=192.168.0.20
```

脚本清除 ROS_HOSTNAME。SDK 默认路径为 `/home/baifuhuang/ref/astribot_sdk_ros1`，可设置 `PI05_SDK_ROOT=/path/to/sdk`。执行桥使用 ROS 系统 Python `/usr/bin/python3`，推理服务使用项目 `.venv`，可分别通过 `ROS_PYTHON`、`PI05_PYTHON` 覆盖。

不加载模型检查采集：

```bash
./run_robot_inference.sh --check-robot
```

相机 topics：`/astribot_camera/{head_rgbd,left_wrist_rgbd,right_wrist_rgbd}/color_compress/compressed`。关节来自 `/{part}/joint_space_states`；笛卡尔实测姿态来自 `/{part}/endpoint_current_states`。ROS 桥按发布者消息定义动态解码，不需要初始化 SDK。超时报告缺失流、消息年龄、解码错误和连接数。接收时间检查不等于硬件同步。

单次推理默认写入 `chunk_seed11.json`、`observation_seed11.json`。循环日志写入 `rollouts/时间/`，包含每轮 observation、chunk、实测 feedback 和误差；`--log-dir`、`--output`、`--observation` 可覆盖路径。只有下发与反馈检查通过才记为 `executed=true`；这不表示语义任务已经成功。失败写入 `execution.status=failed` 并停止机器人。

脚本自动等待 server 就绪，退出时停止自己启动的 server；若已有 checkpoint/device 匹配的 server，则复用并保留。端口已有其他模型会直接报不匹配，不能静默切换。可用 `--port` 更换端口。server 被 SIGKILL（137）会提示检查内存，不再误报端口冲突。

## 单独启动与环境

```bash
./start_server.sh --checkpoint /path/to/checkpoint --device cuda:0 --port 8765
curl http://127.0.0.1:8765/health
```

HTTP server 本身只推理，不控制机器人。保留本地文件输入方式：

```bash
./.venv/bin/python infer_client.py --url http://127.0.0.1:8765 \
  --head head.jpg --left-wrist left.jpg --right-wrist right.jpg \
  --state-json state.json --prompt "put the zebra into the plate." \
  --seed 11 --output chunk_seed11.json
```

迁移到另一台机器时，携带源码、tokenizer 缓存以及 checkpoint 的 `model.safetensors`、metadata 和对应原始 norm stats。推理不需要 `optimizer.pt`。不要直接复制依赖机器绝对解释器路径的 `.venv`；可通过 `./setup_4070_runtime.sh` 创建环境，或对兼容环境执行 `PI05_PYTHON=/path/to/python ./apply_transformers_patch.sh`。`check_4070_runtime.py` 检查 CUDA/BF16 和模型文件。运行时仍需匹配的 NVIDIA 驱动与显存。

SDK 映射、SO3 恢复、插值和反馈失败检测的离线测试：

```bash
/usr/bin/python3 -m unittest test_robot_execution -v
```
