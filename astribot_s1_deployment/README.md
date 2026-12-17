# π0.5 / VQ-VLA 真机部署与少示范实验（Astribot S1）

[新机迁移与环境复现指南](SETUP_NEW_MACHINE.md) · [真机试跑启动与停止](PI05_CUP_TRIAL.md) · [VQ-VLA 云端部署指南](vqvla/VQVLA_WEIGHT_AND_SERVER_GUIDE.md)

[实验方案与命令草案](PI05_REAL_ROBOT_LOW_DEMO_PLAN.md) · [现场证据与开发记录](DEVELOPMENT.md) · [实施交接](HANDOFF.md)

## 本地构建和测试

本工程使用 Python 3.8，以兼容当前 Astribot SDK 的本地扩展。创建独立环境并安装项目：

```bash
conda env create -f environment.yml
conda activate jialong
python -m pytest
```

SDK 仿真需指定本机 SDK 仓库路径。命令会启动仅监听 `127.0.0.1:11327` 的 ROS master 和 MuJoCo S1 模拟器，通过 Astribot SDK 执行 joint25 命令，并完成 B/E/R 更新、100 次模拟采集和 180 次模拟评测：

```bash
export ASTRIBOT_SDK_ROOT=/path/to/astribot_sdk
python -m jialong_pi05.cli simulate --output runs/local-simulation
```

本地 B/E/R 更新使用轻量 NumPy 联合偏置策略，验证 manifest、mask、更新计数、checkpoint、SDK 控制和评测落盘。它不执行 π0.5 图像模型推理，也不连接机器人。MuJoCo 仿真本身不提供部署方案所需的三路图像观测。
