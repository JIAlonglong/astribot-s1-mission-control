# 新机迁移与复现指南（Astribot S1 π0.5 + VQ-VLA）

本仓库已将**代码、OpenPI/π0.5 推理服务端、离线 PaliGemma 分词器、Checkpoint 元数据（`norm_stats.json` / `metadata.pt`）、VQ-VLA 云端客户端以及 3 套 Python 环境锁文件**全部打包入库，换机后只需按本指南重建环境并拷入 7.0 GB 模型权重文件即可直接真机部署。

---

## 1. 仓库内已包含 vs 需额外拷入的资产

| 资产 | 是否已在 Git 仓库内 | 路径 / 说明 |
| --- | --- | --- |
| S1 真机控制、50s Rollout、30Hz LeRobot 采集、VLM 判定、回放、只读遥操录制 | ✅ 已入库 | `run.sh`, `stop.sh`, `scripts/`, `configs/` |
| π0.5 推理服务端 + OpenPI 源码 + `uv.lock` | ✅ 已入库 | `vendor/pi05_s1_server/` |
| 离线 PaliGemma 分词器（4.1 MB） | ✅ 已入库 | `vendor/pi05_s1_server/tokenizer_cache/big_vision/paligemma_tokenizer.model` |
| π0.5 Checkpoint 归一化统计与元数据 | ✅ 已入库 | `weights/pi05_lumo_flex/112088/assets/.../norm_stats.json`、`weights/pi05_lumo_50k/50000/...` |
| VQ-VLA 云端客户端 & SSH 隧道脚本 | ✅ 已入库 | `vqvla/`（说明见 `vqvla/VQVLA_WEIGHT_AND_SERVER_GUIDE.md`） |
| 3 套精确环境锁文件 | ✅ 已入库 | `envs/requirements-infer-py311.txt`, `envs/requirements-ros-py38.txt`, `envs/environment-jialong-exact.yml` |
| 权重清单与 SHA256 校验值 | ✅ 已入库 | `weights/WEIGHTS_MANIFEST.json` |
| π0.5 模型权重 `model.safetensors`（各 7.0 GB） | ❌ 超出 GitHub 100 MB 单文件限制 | 见第 4 节单行 `rsync` 拷贝命令（**无需拷贝 13 GB `optimizer.pt`**） |
| Astribot S1 ROS1 SDK（闭源 `.so` 动态库） | ❌ 厂商闭源二进制 | S1 控机通常已预装，或通过环境变量 `PI05_SDK_ROOT` 指定路径 |

---

## 2. 系统前置要求

- **操作系统**：Ubuntu 20.04 + ROS1 Noetic（`/opt/ros/noetic/setup.bash`）
- **GPU（本地跑 π0.5 时需要）**：NVIDIA GPU >= 12 GB 显存（实测 RTX 4070 SUPER 12 GB），驱动 >= `525.60.13`（推荐 >= `560.28.03`）
- **系统工具**：`git`、`ffmpeg`（用于 H.264 `libx264` 录制三路 `cameras.mp4`）、`uv`（构建 Python 3.11 推理环境）

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg
# 如未安装 uv：
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## 3. 克隆仓库并重建 3 套环境

```bash
git clone git@github.com:JIAlonglong/astribot_s1_deployment.git
cd astribot_s1_deployment
```

### 3.1 ROS1 / 真机 SDK 环境（系统 Python 3.8 `/usr/bin/python3`）

真机控制脚本 `scripts/pi05_cup_robot.py` 和 `vqvla/vqvla_client.py` 必须运行在兼容 ROS1 Noetic 与 Astribot SDK 的系统 Python 3.8 下：

```bash
/usr/bin/python3 -m pip install -r envs/requirements-ros-py38.txt
```

### 3.2 本地 π0.5 推理环境（Python 3.11 `.venv`，使用 `uv.lock` 精确复现）

使用内置的 `vendor/pi05_s1_server/setup_4070_runtime.sh` 一键创建 `.venv`（PyTorch 2.7.1 + CUDA 12.6 + OpenPI + LeRobot + 必需的 `transformers` 补丁）：

```bash
bash vendor/pi05_s1_server/setup_4070_runtime.sh
```

> 说明：
> - 脚本会在 `vendor/pi05_s1_server/.venv` 中按 `vendor/pi05_s1_server/openpi/uv.lock` 锁定全部依赖并自动执行 `apply_transformers_patch.sh`。
> - 全量 306 个包的精确导出清单也备份在 `envs/requirements-infer-py311.txt`。
> - 离线 PaliGemma 分词器已内置于 `vendor/pi05_s1_server/tokenizer_cache/big_vision/paligemma_tokenizer.model`，启动服务时 `start_server.sh` 和 `pi05_cup_session.py` 会自动定位该路径，无需外网下载。

### 3.3 测试与可视化 Conda 环境（可选，`jialong`，Python 3.8）

用于运行单元测试 `pytest` 与轨迹对齐分析脚本：

```bash
conda env create -f envs/environment-jialong-exact.yml
conda activate jialong
python -m pytest -q tests
```

---

## 4. 拷入 π0.5 权重文件（`model.safetensors`）

推理**只需要** `model.safetensors`（7.0 GB），**不需要** `optimizer.pt`（13 GB）。`norm_stats.json` 和 `metadata.pt` 已经在仓库的 `weights/` 目录下准备好了。

从旧控机（如 `10.11.12.176`）拷贝默认推荐权重 `pi05_lumo_flex/112088` 到本仓库的 `weights/` 目录下：

```bash
# 默认推荐权重（pi05_lumo_flex/112088，7.0 GB）
rsync -avP baifuhuang@10.11.12.176:/home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_flex/112088/model.safetensors \
  weights/pi05_lumo_flex/112088/model.safetensors

# （可选）基线 C0 权重（pi05_lumo_50k/50000，7.0 GB）
rsync -avP baifuhuang@10.11.12.176:/home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_50k/50000/model.safetensors \
  weights/pi05_lumo_50k/50000/model.safetensors
```

拷贝完成后，用 `weights/WEIGHTS_MANIFEST.json` 中的 SHA256 校验完整性：

```bash
sha256sum weights/pi05_lumo_flex/112088/model.safetensors
# 期望值: b569491bd062b390214d73e6855c0c95f08c94767b582df456dfa866beadc0ac
```

> 放到 `weights/pi05_lumo_flex/112088/model.safetensors` 后，无需任何额外配置，`run.sh` 会自动识别它作为默认权重；也可以通过 `PI05_CHECKPOINT=/your/ckpt/dir` 覆盖。

---

## 5. 配置机器人网络与 Astribot SDK 环境变量

如果新机上 Astribot S1 SDK 路径或 ROS IP 与原机不同，在 `~/.bashrc` 或执行命令前设置：

```bash
export PI05_SDK_ROOT="/path/to/astribot_sdk_ros1"   # 目录内需包含 env.sh
export ROS_MASTER_URI="http://192.168.0.10:11311"
export ROS_IP="192.168.0.20"                        # 改为本机连接 S1 网卡的 IP
export ROBOT_TYPE="S1"
```

其他可选路径覆盖变量（通常保持自动检测即可）：

- `PI05_S1_SERVER_DIR`：自定义 `pi05_s1_server` 目录（默认自动优先使用本仓库 `vendor/pi05_s1_server`）
- `PI05_CHECKPOINT`：自定义 π0.5 checkpoint 目录（默认自动使用 `weights/pi05_lumo_flex/112088`）
- `OPENPI_DATA_HOME`：自定义 tokenizer 缓存目录（默认自动使用 `vendor/pi05_s1_server/tokenizer_cache`）

---

## 6. 启动验证

### 6.1 本地 π0.5 真机部署

```bash
# 1) 只读体检（检查 ROS 相机、关节状态与控制权，不驱动机器人）
bash run.sh check

# 2) 空跑推理链路（启动本地 π0.5 服务并验证 HTTP /health + /infer，不下发动作）
bash run.sh --dry-run

# 3) 真机执行（默认 50s、锁腰部、自动回初位、自动 30Hz LeRobot 录制与结束判定）
bash run.sh --execute --prompt "put the purple block into the cup."

# 4) 急停与安全停止
bash stop.sh
```

### 6.2 云端 VQ-VLA 部署（无需本地 7 GB 权重与本地 GPU）

云端权重位于 H100 服务器 `36.103.197.36`（详情见 `weights/WEIGHTS_MANIFEST.json` 和 `vqvla/VQVLA_WEIGHT_AND_SERVER_GUIDE.md`）。新机只需配置好免密 SSH 私钥（默认 `$HOME/.ssh/vqvla_tunnel_ed25519`，可通过 `VQVLA_SSH_KEY` 指定）：

```bash
# 1) 启动后台直连 SSH 隧道（127.0.0.1:18080 -> 36.103.197.36:18080）
bash vqvla/start_tunnel.sh

# 2) 健康检查与真机空跑 / 闭环执行
bash vqvla/run_vqvla.sh health
bash vqvla/run_vqvla.sh dry-run --prompt "put the purple mug in round woven basket"
bash vqvla/run_vqvla.sh execute --prompt "put the purple mug in round woven basket"

# 3) 安全停止
bash vqvla/stop_vqvla.sh --sdk-stop
```
