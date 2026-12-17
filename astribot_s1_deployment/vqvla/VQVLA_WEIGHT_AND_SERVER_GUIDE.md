# Astribot S1 少示范 VQ-VLA 权重与云端推理服务使用说明

更新时间：2026-11-30  
真机主机说明位置（`10.11.12.176`）：`/home/baifuhuang/jialong_vqvla/VQVLA_WEIGHT_AND_SERVER_GUIDE.md`  
云端服务端目录（`36.103.197.36`）：`/kpfs-intern/jialongliu/projects/vqvla-candidate-geometry/artifacts/astribot-s1-v2-ablation/cloud_server/`

---

## 1. 服务 IP、端口与暴露的接口网址

由于真机主机 `10.11.12.176` 为单张 `RTX 4070 SUPER (12 GB)`，无法原精度加载 `OpenVLA-7B (bf16 ~15 GB)`，因此采用 **云端 H100 推理 + 真机客户端** 架构。

| 项目 | 配置值 |
|---|---|
| **云端算力机 IP** | `36.103.197.36` |
| **云端 SSH 入口** | `ssh -p 1 root@36.103.197.36`（SSH 端口 `1`） |
| **云端服务监听地址与端口** | `http://0.0.0.0:18080`（云端本机 `http://127.0.0.1:18080`，运行在 H100 GPU 0） |
| **真机主机 IP** | `10.11.12.176`（用户 `baifuhuang`，客户端目录 `/home/baifuhuang/jialong_vqvla`） |
| **真机主机映射后访问网址** | **`http://127.0.0.1:18080`**（通过 SSH 隧道映射，避开现有 `vla_server` 的 `8000` 端口） |
| **实测两机网络延迟** | RTT 约 `45 ms`（0% 丢包） |

### 暴露的 HTTP/JSON 接口网址（隧道连通后在 `10.11.12.176` 访问）

| 接口 | 方法 | 网址 | 作用 |
|---|---|---|---|
| **健康检查** | `GET` | `http://127.0.0.1:18080/health` | 查询当前权重路径、解码模式（S5T/H2T）、动作空间契约及推理计数 |
| **动作推理** | `POST` | `http://127.0.0.1:18080/infer` | 传入头部 RGB 图 + 29/34/10 维状态 + 英文指令，返回 `absolute_cartesian29` 动作块 |
| **回合重置** | `POST` | `http://127.0.0.1:18080/reset` | 清空回合级 H2T 时间融合缓存与夹爪迟滞防抖状态（每次新回合前调用） |
| **热切换权重** | `POST` | `http://127.0.0.1:18080/reload` | 不重启服务热加载新的 LoRA adapter（供真机 RFT 迭代后秒级切换权重） |

> 注：`36.103.197.36` 云安全组未对公网直接放行 `18080` 端口（仅放行 SSH 端口 `1`），因此通过下方第 3 节的 SSH 隧道访问 `http://127.0.0.1:18080`。

---

## 2. 权重清单与默认推理配置

所有权重存于云端算力机 `36.103.197.36` 共享盘 `/kpfs-intern/jialongliu/projects/vqvla-candidate-geometry/`：

| 权重版本 | 云端绝对路径（可用于 `--arm-dir` 或 `/reload`） | 说明与推荐用途 |
|---|---|---|
| **默认推荐（当前已加载）**：`arm_B_delta_aug_gripstate/step-448` | `/kpfs-intern/jialongliu/projects/vqvla-candidate-geometry/artifacts/astribot-s1-v2-ablation/arm_B_delta_aug_gripstate/step-448` | **2-demo/任务少示范 SFT v2**。全帧 + 安全图像增强 + 30 Hz `step_delta_from_state` + 旋转行约定 + 左爪开合状态 prompt。Dev 紫杯 `ep364` 方向余弦 `+0.504`、误差比 `0.697`；MuJoCo 闭环 `0` IK 失败、`0` 限位撞击、最低跟踪误差 `148.2 mm`。 |
| **备选对照**：`arm_D_v21_os15/step-320` | `/kpfs-intern/jialongliu/projects/vqvla-candidate-geometry/artifacts/astribot-s1-v2-ablation/arm_D_v21_os15/step-320` | 纯命令增量 + 1.5× 夹爪切换轻度加权 + 20% 夹爪状态 dropout。玉米任务方向余弦 `+0.316`、夹爪切换命中率 `54.2%`（跨日期 `67.9%`）、无约束合法率 `96.9%–98.4%`。 |
| 历史旧基线：`step-192` | `/kpfs-intern/jialongliu/projects/vqvla-candidate-geometry/artifacts/astribot-s1-sft-convergence-v1/step-192` | 早期 64 窗无增强旧版，仅作参考对照，不推荐上真机。 |
| 底座模型 | `/kpfs-intern/binz/vqvla-efficiency-20261115/checkpoints/openvla-7b` | OpenVLA-7B（bf16） |
| 冻结动作 Codec | `/kpfs-intern/binz/vqvla-efficiency-20261115/checkpoints/vq-vla-weight/action_tokenizer_weight/all_data_vq.pth` | 4 层残差 VQ（每层 256 码本） |

### 支持的双任务英文指令（部署时原样传入 `prompt`）
1. `put the purple mug in round woven basket`（左臂把紫色杯子放进圆形编织篮）
2. `put the corn in round woven basket`（左臂把玉米放进圆形编织篮）

### 服务端内置推理机制
- **按残差层合法词表掩码**：`constrain_codes=True`（100% 合法输出）
- **S5T 多样本连续均值**：`N = 5, T = 0.7`（1-prefill KV-cache 批采样；平移取均值、旋转矩阵 SVD 投影回 SO(3)、夹爪取连续均值）
- **H2T 时间融合**：`exec_steps = 2, te_alpha = 0.5`（每执行 2 步重规划，与上一次计划重叠部分加权融合）
- **夹爪迟滞防抖**：连续 2 步预测 `>= 65.0` 才闭合、`<= 35.0` 才张开，防止误触发提前闭爪自锁

---

## 3. 云端服务管理与 SSH 隧道建立

### 3.1 云端服务启停（在 `36.103.197.36` 上）
```bash
# 查看健康状态
ssh -p 1 root@36.103.197.36 "curl -s http://127.0.0.1:18080/health"

# 停止 / 启动云端服务
ssh -p 1 root@36.103.197.36 "bash /kpfs-intern/jialongliu/projects/vqvla-candidate-geometry/artifacts/astribot-s1-v2-ablation/cloud_server/stop_server.sh"
ssh -p 1 root@36.103.197.36 "bash /kpfs-intern/jialongliu/projects/vqvla-candidate-geometry/artifacts/astribot-s1-v2-ablation/cloud_server/start_server.sh"
```

### 3.2 直连 SSH 隧道管理（在 `10.11.12.176` 上单跳直连，不依赖 Mac）
已为 `10.11.12.176` 配置专用免密隧道密钥 `~/.ssh/vqvla_tunnel_ed25519` 并授权至 `36.103.197.36`，通过现成 SSH 端口 `1` 单跳映射 `127.0.0.1:18080 -> 36.103.197.36:18080`（实测 `/health` RTT `93 ms`，端到端 S5T 推理 `~356 ms`，其中云端 H100 推理 `~205 ms`）：
```bash
cd /home/baifuhuang/jialong_vqvla

# 后台常驻启动直连隧道（当前已运行）
bash start_tunnel.sh

# 停止直连隧道
bash stop_tunnel.sh

# 或前台运行调试
bash tunnel.sh
```

---

## 4. 真机主机 `10.11.12.176` 常用命令

隧道连通后，在 `10.11.12.176` 的 `/home/baifuhuang/jialong_vqvla` 目录下操作：

```bash
cd /home/baifuhuang/jialong_vqvla

# 1. 健康检查 + 延迟测试（不动机器人）
bash run_vqvla.sh health

# 2. 端到端冒烟推理测试（发测试图 + 29D 标准位姿，校验输出形状与耗时，不动机器人）
bash run_vqvla.sh smoke

# 3. 连接真机 S1 相机与状态的只读影子推理（dry-run，不下发运动）
bash run_vqvla.sh dry-run --prompt "put the purple mug in round woven basket" --execute-steps 2

# 4. 真机闭环执行（确认桌面安全后由现场操作员启动；默认锁底盘/躯干/头部，仅左臂，30s 超时）
#    轨迹自动落盘到 /home/baifuhuang/jialong_vqvla/collected_rft 供后续做 RFT
bash run_vqvla.sh execute --prompt "put the purple mug in round woven basket" --execute-steps 2 --speed 0.5 --deadline 30

# 5. 随时提前安全停止
bash stop_vqvla.sh

# 6. 热切换云端 LoRA 权重（例如切到 arm_D 或新训的 RFT checkpoint）
bash run_vqvla.sh reload /kpfs-intern/jialongliu/projects/vqvla-candidate-geometry/artifacts/astribot-s1-v2-ablation/arm_D_v21_os15/step-320
```

---

## 5. HTTP API 直接调用示例

```python
import base64, json
from urllib.request import Request, urlopen

# state 为 29 维 absolute_cartesian29（行约定 SO(3)）：
#   [0:9]   torso (xyz + R第1行 + R第2行)
#   [9:18]  left arm (xyz + R第1行 + R第2行)
#   [18]    left gripper (0=open, 100=closed)
#   [19:28] right arm
#   [28]    right gripper
# 也兼容 34 维原始 pose 或 10 维左臂状态
payload = {
    "images": {"head": base64.b64encode(jpeg_bytes).decode("ascii")},
    "state": state29,
    "prompt": "put the purple mug in round woven basket",
    "decode_mode": "s5t",   # "s5t" 或 "greedy"
    "reset": False,         # 回合首帧可传 True
    "seed": 0,
}
req = Request(
    "http://127.0.0.1:18080/infer",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
resp = json.loads(urlopen(req, timeout=15).read().decode("utf-8"))
actions_32x29 = resp["actions"]            # 兼容 s1_rollout_runtime.py，执行前 execute_steps=2 步
left_chunk_5x10 = resp["left_chunk_5x10"]  # 原始左臂 5 步绝对目标
```

---

## 6. 衔接真机 RFT 闭环步骤
1. 用当前 `arm_B/step-448` 在与训练示范相近的摆放区域固定跑 **10–20 次无接管尝试**（日志与录像存于 `runs/` 与 `collected_rft/`）。
2. 人工复核录像标注成败；只要自主成功率达到 **10%–20%**（每任务 ≥ 2–3 条完整无接管成功轨迹），即达到 RFT 准入门槛。
3. 将成功轨迹同步至 `36.103.197.36`，在 H100 上混合原 2 条示范训练 RFT LoRA（约 3–5 分钟），再通过 `/reload` 热切新权重在同场景交错评测。
