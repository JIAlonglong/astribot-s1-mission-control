# 现场证据与开发记录

## 2026-11-29 只读资产调研

本次交付为 [实验方案](PI05_REAL_ROBOT_LOW_DEMO_PLAN.md)、本记录、[实施交接](HANDOFF.md) 和两份 JSON 证据。现场数据的读取范围包括本地代码、checkpoint header/metadata、数据集 metadata、少量 parquet/HDF5/视频样本、系统资源和 ROS master topic 登记。NAS 检查限于已定位目录的浅层列表与小型 JSON。实际机器人运动、SDK 初始化、训练、真机采集、下载、服务启动的执行次数均为 0。写入范围为 `/home/baifuhuang/jialong`。

首次资源与资产快照时间为 `2026-11-29T06:29:48+00:00`，HDF5 和 NAS 补充记录各自保存 UTC 时间。下文“已验证”指可由文件或只读查询复核的事实。“推断”描述由这些事实支持的判断。“待确认”需要额外来源或后续实验验证。正式参数以主方案中的建议值和未来冻结登记为准。[资产快照](evidence/asset_inventory.json)

### 本地说明与核查方法

已读取 `workspace/astribot_pi/AGENTS.md`、`workspace/vlash_client/AGENTS.md`、采集仓 AGENTS 与按日期排列的全部 `docs/progress/*.md`、部署 README/SDK 指南、遥操作 README，以及涉及其它项目的 `workspace/yht/memory_pi/doc/HANDOFF.md`。`jialong` 起初为空，定位范围内未发现已有 `PI05_REAL_ROBOT_LOW_DEMO_PLAN.md`。本目录新建该唯一方案，README 仅放入口，实施和证据分别写入 HANDOFF 与 DEVELOPMENT。[采集约定](/home/baifuhuang/Music/vr_save_data_server/AGENTS.md) [部署说明](/home/baifuhuang/suheng/pi05_s1_server/README.md)

检查使用 `rg`、文件 stat、JSON、stdlib zipfile、受限 metadata 反序列化、`git rev-parse`/`git diff --name-only`、GPU/磁盘/RAM/CPU 查询。metadata 读取只允许 pathlib 类型和惰性的 flax filter 标记。C0 完整权重计算 SHA256，其余权重主要核对文件体积、safetensors header 与 metadata。数据抽样使用本地已有依赖。HDF5 检查使用采集仓指定的 `astribot` 环境，实际解释器为 `/home/baifuhuang/miniconda3/envs/astribot/bin/python3`。仓库说明中的 `/home/baifu` 是本机已过期的路径。

### 1. 机器人、观测与控制

| 状态 | 发现与依据 | 需要补充的内容 |
| --- | --- | --- |
| 已验证 | 本地部署合约为 Astribot S1 双臂，两臂各 7 关节，含底盘 3、躯干 4、双夹爪各 1、头 2，共 25 维 | 具体机身 ID、硬件状态 |
| 已验证 | 模型观测为头、左腕、右腕三路压缩 RGB，保存源 stamp 和接收时序摘要 | 相机型号、曝光、外参和标定版本 |
| 已验证 | ROS master 元数据查询返回 32 个相关登记 topic，包含 head/torso/双腕 RGBD、head_stereo 及关节状态 | 登记 topic 的实时消息频率、新鲜度与同步误差 |
| 已验证 | joint25 执行通过 `set_joints_position`，`control_way=direct`，`use_wbc=False`，`add_default_torso=False` | SDK/底层控制合约、实际驱动频率 |
| 已验证 | CLI 默认 execute_steps=8、fps=30、speed=0.25、control_hz=250、RTC 关闭，joint25 默认 current state | 真机时延、实际 chunk 持续时间及适用速度 |
| 已验证 | SDK 初始化后保持 desired 关节目标，执行中检查控制权、反馈新鲜度及跟踪误差，退出调用停止接口 | 物理急停、接管按键、负责人操作规程 |
| 已验证 | 有从 HDF5/NPY 初始姿态执行 `go_to_init_pose()` 的入口 | 本轮可用的姿态文件和复位验收标准 |

部件与观测来源见 `robot_observation.py`，观测桥的 age/skew gate 基于本机接收时钟。当前 `max_age=1s`、`max_skew=0.25s` 属于已有部署容差。训练时间对齐还需要源时钟映射和连续流记录。各部件内部沿发布者数组顺序使用，采样只验证维数，关节名称映射需要单独核对。[部件与观测](/home/baifuhuang/suheng/pi05_s1_server/robot_observation.py:18) [源时间戳](/home/baifuhuang/suheng/pi05_s1_server/robot_observation.py:78) [新鲜度判定](/home/baifuhuang/suheng/pi05_s1_server/robot_observation.py:99) [topic 快照](evidence/ros_topics.json)

`robot_rollout.py` 的 CommandRecorder 在 SDK 调用返回后记录目标、wall/monotonic 时间和 chunk ID。命令发送与物理跟踪分别有日志/检查，完整的测得 state 流仍需连续记录。250Hz 线程在线性插值阶段发送命令，在观测和 HTTP 推理阶段保持上一目标。执行前缀由 `actions[skip:skip+execute_steps]` 选取，随后等待 0.3s 并抓取反馈。[命令记录](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:35) [SDK 发送](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:238) [插值循环](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:281) [执行前缀](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:544)

已定位 VR driver、手柄保存触发与采集服务。`astribot_joy_debug.py` 中 HOLD 可触发 begin_save，采集基类接收 begin_save/stop_save/save_in_disk/force_save_in_disk/abnormal_delete 等指令。具体当前启用栈、控制权转移、接管记录通道和人手操作方式待现场确认。[遥操作入口](/home/baifuhuang/Music/astribot_vr_driver/README.md) [手柄入口](/home/baifuhuang/workspace/vlash_client/script/base/astribot_joy_debug.py:134) [保存状态机](/home/baifuhuang/Music/vr_save_data_server/scripts/save_data_server_base.py) [复位入口](/home/baifuhuang/workspace/vlash_client/script/astribot_eval_execute.py:151)

### 2. 权重身份与适配范围

| 已定位资产 | 已验证身份/体积 | 本轮适用性与未知项 |
| --- | --- | --- |
| `suheng/pi05_s1_server/ckpts/pi05_lumo_50k/50000` | metadata 为 `pi05_s1_joint25`、step 50000、exp `pi05_lumo_50k`，π0.5、gemma_2b + gemma_300m、dim32/horizon32、future modality 关闭，单权重 7,473,091,464 bytes、812 tensors | 推荐 C0，属于已有 S1 适配权重，原训练任务与完整 manifest 待补 |
| 同根 `ckpts/pi05_lumo_flex/112088` | `pi05_flex_joint25`、step112088、exp `flex_1epoch_local`，metadata batch4，同大小单权重 | 单独的适配权重，stats 与 lumo50k 不同 |
| `zhk_project/openpi-astribot/checkpoints/20260319_pi05_shovel_popcorn/36000` | 权重同为 7,473,091,464 bytes、812 tensors，存在 `assets/shovel_popcorn` | config 使用 Cartesian SO(3) state/command，动作空间需按其原训练合约处理 |
| `workspace/waikei_ws/checkpoints/pi_05_arrange_flowers_baseline_ep600/{8400,16800,25200}` | 三份同大小单权重，16800 有部署 adapter 证据，父目录存在原始 32 维统计量 | 已有 adapter 为 Cartesian29，指南记录 WBC 失败，完整任务执行证据待补 |
| NAS 两处 `pi05_base_bfloat16` | 每处两片 4,984,803,128 + 2,248,847,232 bytes、索引及 config，`Pi05Model`/π0.5/BF16/chunk32/max_action_dim32 | base 命名和结构可复核，官方来源、文件校验与单文件 OpenPI loader 兼容待确认 |
| NAS `checkpoints/pi05_pnp/checkpoint-{80000,90000,100000}` | 浅层目录存在，100000 的 config 与两分片可读，fm_loss_weight=1、ar_loss_weight=1 | 训练来源、机器人合约、成功与干预标签待确认 |

详细 checkpoint 路径、header 摘要、统计量 hash 和 metadata 摘要已写入 JSON。花卉和爆米花权重的资产目录名与维度需要结合原 config 解读。[checkpoint 清单](evidence/asset_inventory.json) [爆米花配置](/home/baifuhuang/zhk_project/openpi-astribot/src/openpi/training/config.py:876) [花卉 adapter](/home/baifuhuang/suheng/pi05_s1_server/checkpoint_profile.py) [花卉执行记录](/home/baifuhuang/suheng/pi05_s1_server/SDK_REAL_ROBOT_GUIDE.md:238)

另浅查到 `Pictures/kai0_s1_tea_bag_awbc_fixed_top10_pytorch_86336`、对应 rollout_0608_half_45604、`bys_projects/ckpts/pour_water_diversity_{baseline,trace}/checkpoint-18162`，以及 NAS pi05_pnp_t1/bag/cap/fold 等目录名。这些资产的完整性、π0.5 身份和机器人合约尚待深入核查。仅发现末片的目录继续记为部分文件。目录副本的独立性和去重均待建立。

#### 推荐 C0 的可复核身份

| 文件 | 完整 SHA256 |
| --- | --- |
| `ckpts/pi05_lumo_50k/50000/model.safetensors` | `1687c889d98c7318ca871c7f126011e0fbb6f55241882cc501468b9430337a6a` |
| 该 checkpoint 的 `assets/local_s1_joint25/norm_stats.json` | `2eb4eed36ec4e9d974c888415b46e7504d92d85041804a5662578edbf085fc0d` |
| 部署根 `assets/pi05_s1_joint25/local_s1_joint25/norm_stats.json` | 同上 |
| flex 的 `assets/local_s1_joint25/norm_stats.json` | `758fe27bd46096b5478fabdc18b48451c84a556c711cafb0fe68707ce7dae7bc` |

C0 与 flex 的 state/actions mean/std/q01/q99 均为 32 维。相同统计量文件名下存在不同内容，正式实验须记录文件 hash。C0 metadata 指向的旧 base 路径为 `/kpfs-intern/henleysu/Q4DIT/experiments/flowwam_pi05_modality/01_pi05_base/pytorch`，本机缺少该原路径及原训练 manifest。本地 `s1_manifest.json` 当前为 `datasets=[]`、`eligible_anchors_32=0`。README 的部分旧 C0 示例路径遗漏 `ckpts`，本方案使用已验证的实际路径。[本机 manifest](/home/baifuhuang/suheng/pi05_s1_server/s1_manifest.json) [实际 C0 目录](/home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_50k/50000)

### 3. 执行证据和现有数据

#### joint25 rollout 的证据覆盖

| 根目录 | 目录数/有 chunk 数 | chunk 状态 | 元数据与媒体 |
| --- | --- | --- | --- |
| 部署根 `rollouts` | 18 / 13，另 5 个空目录 | completed117、failed7，共124 | 该根各 run 中 run.json、sdk_commands.jsonl 和 MP4 的覆盖均为 0 |
| 部署根 `action_record` | 15 / 15 | completed107、failed15，共122 | 每 run 有 run.json 与命令 JSONL，每 run 至少一个 failed，run 中 MP4 覆盖为 0 |

上述 completed 是前缀下发及跟踪检查的状态。指南记载 lumo50k 在 2026-11-12 做过两轮、每轮两步、speed0.1 的接口测试，最大关节反馈误差约 0.0226/0.0180rad。现有文件可支持短程闭环接口验证，完整抓放成功、原始录像与无接管标签仍待建立。[语义说明与历史短测](/home/baifuhuang/suheng/pi05_s1_server/SDK_REAL_ROBOT_GUIDE.md:232) [逐 run 安全摘要](evidence/asset_inventory.json)

action_record 多数为 flex、RTC 开启、execute25、speed0.5/0.6 的历史运行。obs JSON 是重规划时的稀疏图像，feedback 是 chunk 末尾采样。推断这些记录不足以直接导出覆盖整段尝试的真实时间训练流。两候选任务的依据来自 zebra 入盘、yellow block 入 pink plate 等 prompt，现场物料和实际任务成功均须确认。[记录与执行逻辑](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:461)

`suheng/pi05_s1_server/cvap/runs` 另有 18 个 MP4，并存在名称带 success1 的文件。该根属于另一套 CVAP 服务，示例任务为 no61 容器靠墙、openloop80 步、dt0.1875、CFG3、端口6300。其模型归属、完整成功和无接管证据待核对。源 run.json 包含认证字段，本报告与 JSON 仅摘取必要的安全摘要。[CVAP 媒体根目录](/home/baifuhuang/suheng/pi05_s1_server/cvap/runs)

#### LeRobot/parquet 资产

| 已验证的扫描范围 | metadata 及文件计数 | 字段与可用性 |
| --- | --- | --- |
| `zhk_project/Datasets/shovel_popcorn` 下 10 个带 info 的数据集 | metadata 合计366 episodes，366 parquet，`videos/**/*.mp4` 共1464 | 任务为纸杯舀爆米花，30Hz、S1-stationary，各目录 split 仅列 train，四个10201135目录具有相同 info hash，独立 episode 去重待做 |
| `zhk_project/openpi-fortyfive/Datasets/dreamlake_data/lerobotv2/lerobotv2` | 104 episodes、57,852 frames、104 parquet、videos 下312 MP4 | tasks仅列teleoperation，具体任务语义待核对prompt/录像，30Hz，split train0:104，sample含joint25命令/状态、prompt及Cartesian字段 |
| `vla_server/examples/data/lerobot_so3_data_30hz` | 5 episodes、2,907 frames、5 parquet、videos 下15 MP4 | 30Hz，split train0:5，sample含joint25、reward/value/advantage/action_token，任务为服装折叠 |
| `workspace/astribot_pi/data/{coffee,coffee2,milktea}` | 每目录3个松散 parquet | 完整 metadata、任务语义及划分待补 |

shovel 示例 `10292356_002` 为50 episodes、41,243 frames、train0:50。抽样 parquet 为737行，包含25维 command/state、timestamp、episode/frame/index/task_index、Cartesian/pose字段和advantage。dreamlake 与 so3 分别抽样838行、521行。三份抽样的字段列表见 JSON，所抽列中成败与干预标签覆盖尚未建立，reward/advantage 的生成来源也待确认。[数据与抽样清单](evidence/asset_inventory.json)

每个上述主要数据根各读取一份 parquet，并解码一段视频的首帧。视频分别为H264/HEVC/MPEG4、30fps、1280×720。该检查证明这些文件可打开、所抽帧可解码。整集连续解码、时间间隔分布、动作命令来源、任务结果标注与原始视频 lineage 均需后续批量审计。表中 MP4 计数只覆盖 `videos` 子目录，全根目录另有转码/导出副本，去重后才可统计独立来源。[抽样覆盖记录](evidence/asset_inventory.json)

#### HDF5 调试样本

| 已读取文件类别 | 帧数/时间轴 | 标签与来源 |
| --- | --- | --- |
| `outputs/translated_control_mode_preview/*episode_1.hdf5` | 393帧，median Δt=0.0332527s | episode_success=1，mode0共300帧、mode1共93帧 |
| `outputs/translated_control_mode_preview_ep2_jpeg/*episode_2.hdf5` | 865帧，median Δt=0.0331836s | episode_success=1，mode0共450帧、mode1共415帧 |
| 对应两个 `translator_input_control_mode_preview*/*episode_abs_*.hdf5` | raw分块结构、255/510个dataset | 有control_mode/episode_success及debug attrs，raw中缺少标准time/control_mode_labels属其schema差异 |

这四个文件均可只读打开，两个standard样本含mode切换，属于调试记录。它们需要依照原控制模式含义与干预事件核对资格，当前列入接口样本。两份raw的attrs未见新版finalized标记，需结合旧版来源与debug证据判断完整性。[HDF5 逐文件摘要](evidence/asset_inventory.json)

### 4. 数据与训练接口核查

| 已验证行为 | 研究中需要完成的实现/核验 | 源码依据 |
| --- | --- | --- |
| joint25非夹爪相对同一anchor state，夹爪绝对，推理恢复绝对目标 | 核查单位、frame、关节名、开闭方向、统计量往返 | [s1_action.py](/home/baifuhuang/suheng/pi05_s1_server/s1_action.py:10) |
| S1Mixture按合法anchor串联，全32帧窗口，尾31个anchor排除 | 白名单及任务/来源/episode均衡，重采样与来源审计 | [S1Mixture](/home/baifuhuang/suheng/pi05_s1_server/s1_pi05.py:127) |
| S1Inputs只返回既定观测和actions，Quantile norm后pad到32维 | mask须穿过输入变换、collate/Observation及trainer，最终消费mask | [输入变换](/home/baifuhuang/suheng/pi05_s1_server/s1_pi05.py:194) [归一化配置](/home/baifuhuang/suheng/pi05_s1_server/s1_pi05.py:229) |
| π0.5 forward构造连续动作flow，标签noise-actions，逐元素MSE | 同一连续动作监督接口，按真实有效维度与时间mask归约 | [FM目标](/home/baifuhuang/suheng/pi05_s1_server/openpi/src/openpi/models_pytorch/pi0_pytorch.py:376) [逐元素loss](/home/baifuhuang/suheng/pi05_s1_server/openpi/src/openpi/models_pytorch/pi0_pytorch.py:433) |
| trainer用losses.mean，AdamW全部model.parameters，warmup后constant | E/R匹配更新、有效batch、参数清单、优化器和precision，补RNG/采样器恢复 | [optimizer](/home/baifuhuang/zhk_project/openpi-fortyfive/scripts/train_pytorch.py:466) [scheduler](/home/baifuhuang/zhk_project/openpi-fortyfive/scripts/train_pytorch.py:490) [loss归约](/home/baifuhuang/zhk_project/openpi-fortyfive/scripts/train_pytorch.py:579) |
| global_step在optimizer后加1并保存，条件含steps−1及interval | 固定最终真实update点，控制多余保存及存储峰值 | [保存条件](/home/baifuhuang/zhk_project/openpi-fortyfive/scripts/train_pytorch.py:149) [计数位置](/home/baifuhuang/zhk_project/openpi-fortyfive/scripts/train_pytorch.py:680) |
| translator缺失/非法episode_success回填1，缺失control_mode回填[]，空列表输出全0 | 实验导出严格检查原字段存在性、起始模式、事件通道和确定标签 | [标签默认值](/home/baifuhuang/Music/vr_save_data_server/scripts/hdf5_translator_abs.py:42) [全零回填](/home/baifuhuang/Music/vr_save_data_server/scripts/hdf5_translator_abs.py:75) |
| 部分锁定部件command缺失时复制state | 记录fallback来源，真实command监督需采用实际保持命令或共同mask | [fallback](/home/baifuhuang/Music/vr_save_data_server/scripts/hdf5_translator_abs.py:349) |
| command/state各自nearest对齐 | 加源时钟映射、因果可用观测、前值保持command与误差阈值 | [state对齐](/home/baifuhuang/Music/vr_save_data_server/scripts/hdf5_translator_abs.py:924) [command对齐](/home/baifuhuang/Music/vr_save_data_server/scripts/hdf5_translator_abs.py:937) |
| 采集常量为camera30/joints500/TF100/pose100Hz | 实测到达/丢帧、驱动命令与measured state分流，保留原始数据 | [采集常量](/home/baifuhuang/Music/vr_save_data_server/scripts/save_data_server_abs.py:49) |
| raw使用.tmp_recording，finalize attrs后原子转正式名 | 完整性与中断文件检测，实验失败保留 | [原子完成](/home/baifuhuang/Music/vr_save_data_server/scripts/raw_hdf5_lifecycle.py:43) [采集finalize](/home/baifuhuang/Music/vr_save_data_server/scripts/save_data_server_abs.py:1448) |

训练调度入口为 `s1_pi05.py smoke/smoke-ddp/train`，通过 OPENPI_ROOT 找完整 trainer。bundled OpenPI 与默认路径下缺少该训练脚本，已定位的候选是 `zhk_project/openpi-fortyfive/scripts/train_pytorch.py`。模型与trainer的依赖兼容、mask贯通、恢复可复现及最终update点需先做离线验收。模型权重加载使用单个 `model.safetensors`，NAS双分片的接入需要单独核对。[训练入口](/home/baifuhuang/suheng/pi05_s1_server/s1_pi05.py:275) [动态trainer路径](/home/baifuhuang/suheng/pi05_s1_server/s1_pi05.py:360) [单文件装载](/home/baifuhuang/zhk_project/openpi-fortyfive/scripts/train_pytorch.py:453)

本地 tokenizer 为4,264,023 bytes，完整SHA256为 `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`。其存在可支持离线准备，完整模型装载和依赖解析仍待验收。[本地依赖hash](evidence/asset_inventory.json)

mask 贯通还涉及 bundled `models/model.py` 的 Observation/from_dict 与 `training/data_loader.py` 的 batch 转换。当前 standard loader 返回 `(Observation, actions)`，新增字段需要与 trainer 约定同时修改，并校验归一化、padding 与图像变换对 mask 的保留。[Observation](/home/baifuhuang/suheng/pi05_s1_server/openpi/src/openpi/models/model.py:83) [batch 转换](/home/baifuhuang/suheng/pi05_s1_server/openpi/src/openpi/training/data_loader.py:560)

### 5. 代码版本与源文件身份

| 仓库 | HEAD | `git diff --name-only` 发现的已有改动 |
| --- | --- | --- |
| `zhk_project/openpi-fortyfive` | `53101a61f62566d01faecc89ae50622ba5d50603` | pyproject.toml、scripts/astribot_policy_client.py、uv.lock |
| `zhk_project/openpi-astribot` | `e885d71646cb69e2dd84e78dfe7d23fd0f26e926` | 空列表 |
| `Music/vr_save_data_server` | `b2f50a14c4c74bf3621a34baef8f8470e7695f62` | 空列表 |
| `Music/astribot_vr_driver` | `cac1eccdbde68306251688cba066beee9dd7c5b9` | 空列表 |
| `ref/astribot_sdk_ros1` | `182452c661a1ec9afe7f643ef391319a5eb24444` | 空列表 |
| `vla_server` | `c9d6f78151e31475b6f28698fb7ea1abcdac42aa` | scripts/infer/infer.sh、scripts/infer/infer_pi05_qfae_encoder.sh |

上述diff字段仅覆盖未暂存的tracked改动。staged与untracked状态需要实施时另核对。部署根与其bundled OpenPI缺少git身份，已为18个关键源文件保存SHA256，并补记候选trainer的pyproject/uv.lock hash。正式运行还应归档实际代码副本、全部本地改动与环境版本。[版本与源码hash](evidence/asset_inventory.json)

### 6. 资源快照与实际预算边界

已验证本机 GPU 为 RTX4070SUPER、12,282MiB，快照已用836MiB、driver550.144.03。CPU为i5-14600K、20 logical CPU/14 cores。RAM31GiB、available19GiB，swap975MiB中916MiB已用。root915G，available116G、87%已用。CIFS挂载 `/mnt/nfs_share` 可读，显示943T总量、178T可用，实际写配额和带宽待核对。[资源快照](evidence/asset_inventory.json)

网卡地址 `10.11.12.176/24` 与 `192.168.0.20/23` 为up，默认路由经 `10.11.12.1`。NAS文件和ROS master的只读查询已成功。公网与外部训练机连通性待验证。实验准备按现有本地权重、tokenizer和依赖组织离线资产。[ROS查询结果](evidence/ros_topics.json)

推断本机显存优先满足后续单模型推理验证，全参数训练可行性尚未建立。bundled README资源参考为推理>8GB、LoRA>22.5GB、full>70GB，属于软件文档估计。主方案建议另落实80GB级训练设备，并测batch4的实际峰值。真机运行、复位、标注、保存与训练耗时当前均待测，预算公式和独立小规模计时方案见主方案第8节。[文档资源参考](/home/baifuhuang/suheng/pi05_s1_server/openpi/README.md:28)

单个现有完整checkpoint约20.95GB。按三组各一份及一份保存临时空间，约83.79GB。当前trainer在建议steps/interval设置下还会保存999/1000和499/500两份，六份完整产物约125.68GB，加临时空间约146.63GB。实施时应修正最终保存条件或按实际产物数落实外部存储。录像、raw、转码、备份与已有C0另计。

### 7. 待实施与验收

主方案已经登记了两候选任务、固定5-demo、B1000/E500/R500、任务与episode均衡、零正例回退、100次训练采集、180次测试、场景/时间分块、异常分母、95%区间、D10独立扩展及成本计算。所有训练、推理和时间参数属于建议，实施顺序与验收见HANDOFF。[主方案](PI05_REAL_ROBOT_LOW_DEMO_PLAN.md) [实施交接](HANDOFF.md)

必须由现场负责人集中补齐的四类信息是机器人/操作、任务/来源、算力/存储、人力/时段，具体内容见主方案第11节。其余接口工作已经定位到源码。下一阶段应先完成离线接口核验与数据生命周期改动，再通过有上限的独立工程试次冻结正式实验。

### 8. 文档验收记录

已解析两份证据JSON，逐项核验Markdown本地链接，静态检查五段Bash草案与其中Python heredoc语法，并复核18份关键源码和4份本地依赖/环境文件hash。CLI参数和TrainConfig字段与本地定义作静态对照。数据smoke、模型装载、训练、显存、动作时序和闭环表现仍待下一阶段执行验证。

## 9. `jialong` 本地工程构建记录

### 2026-11-29：工程入口与离线合约

本目录此前只有实验设计、现场证据和交接文档，没有 Python 包、环境定义、测试或可执行构建入口。新增 `jialong_pi05` 包，包含 joint25/horizon32 manifest、episode allowlist、确定性合成数据、任务/来源/episode 采样、action-valid mask、masked MSE、rollout 记录、B/E/R 评测槽位与分析。新增 `pyproject.toml`、`environment.yml` 和单元测试。

数据和模型部分为本地工程验证实现。`TaskDeltaModel` 是任务条件的 25 维线性关节偏置策略，训练仅使用 NumPy，用于验证样本 mask、更新预算和 checkpoint lineage。它没有加载 C0 权重，也没有实现 OpenPI π0.5 的视觉编码器或 flow-matching 网络。

### 2026-11-29：SDK 与 MuJoCo 路径核验

本机已定位 Astribot SDK 源码 `/home/baifuhuang/workspace/guanming_project/astribot_sdk` 和 SDK 文档指定的 S1 MuJoCo 模型。只读检查确认该 SDK 仓库存在未提交的 `env.sh`、`examples/103-move_to_joint_position.py` 改动，本工程未修改这些文件。SDK 使用 Python 3.8 二进制扩展，Astribot 模型的 MuJoCo metadata 为 `nq=35`、`nv=35`、`nu=25`。仿真控制器公布七个 joint groups，合计 25 维，顺序与部署代码 `PARTS` 一致。

初次 SDK 加载暴露了本机动态链接缺口。SDK 附带 `third_party/drake-dev_1.26.0-1_amd64-focal.deb`，其中包含 `libdrake_lcm.so`、`libdrake_marker.so`、`libtbb.so.12` 和 `libmosek64.so.10.1`。当前工程采用解包到 `.cache/drake` 并通过子进程 `LD_LIBRARY_PATH` 使用的方式，不写入系统目录。SDK 的 Cython 扩展以 `sdk_core.script` 和 `robotics_library_py` 作为编译时包名，本机 SDK 仓库缺少 `core/astribot_api/sdk_core` 子模块工作树。加载适配会通过已存在的 `.so` 扩展创建对应包入口并映射到现有 `Astribot` Python client。未启动 SDK client 前已完成 import smoke。

MuJoCo 使用隐藏的 offscreen viewer。本机执行环境没有设置 `DISPLAY`，但可访问本地 X11 `:1`，启动器会选择可用的本地显示。仿真流程将独占本地 ROS master `http://127.0.0.1:11327`，启动前检查端口空闲，拒绝连接非 loopback master。SDK 控制端会以 `direct`、`use_wbc=False`、`add_default_torso=False` 发送关节组目标，并读取 SDK measured joint state。每个 attempt 均记录 command、measured state、逻辑时间、成功/超时事件和控制停止状态。

### 本地执行边界

计划执行 B 组 1,000 次、E/R 各 500 次 NumPy 策略更新，之后让 B 在 MuJoCo 上进行每任务 50 次成功轨迹采集，再运行 B/E/R 每任务 10 场景、每场景 3 次的共 180 个评测槽位。该流程不连接真实机器人。MuJoCo SDK 仿真不提供 PI0.5 部署需要的同步三路相机观测，所以这里验证的是 SDK 关节控制和反馈、reset/stop 生命周期、工程数据合约、训练预算、checkpoint 和调度/结果落盘，不能作为真实 π0.5 闭环成功率证据。

### 环境和复现命令

```bash
conda env create -f environment.yml
conda activate jialong
python -m pytest
export ASTRIBOT_SDK_ROOT=/path/to/astribot_sdk
python -m jialong_pi05.cli simulate --output runs/local-simulation
```

完整仿真结果保存于 `runs/local-simulation-sdk-data/`，包括 B/E/R manifest 与权重、训练元数据、100 条采集 attempt、预生成评测 schedule、180 条评测 attempt、分析报告，以及 `roscore` 和 MuJoCo 启动日志。该目录是本轮最终验收结果。更早的调试目录保留了启动错误、策略修正前的失败结果和中断运行，不应与最终结果合并统计。

### 2026-11-29：独立环境与实际 SDK 仿真验收

本地 Astribot SDK 位于 `/home/baifuhuang/workspace/guanming_project/astribot_sdk`，其中包含 Python client、S1 机器人配置、MuJoCo 模型、ROS 消息生成结果及 Drake 运行库 deb。SDK 仓库原有未提交改动 `env.sh` 和 `examples/103-move_to_joint_position.py` 保持原样。MuJoCo 采用该 SDK 仓库的 S1 模型，控制端通过 SDK 的 `Astribot` client 与关节 ROS topic 通信，并非直接写 MuJoCo actuator。

创建并使用独立 Conda 环境 `jialong`。实测解释器为 Python `3.8.20`，NumPy `1.24.3`，MuJoCo `3.2.3`，OpenCV `4.10.0`，h5py `3.10.0`，PyYAML `6.0.3`，filterpy `1.4.5`，cryptography `47.0.0`。SDK 所需 ROS Noetic Python 包和 `astribot_msgs` 来自系统 ROS/SDK 的已构建目录，其余上述 Python 依赖来自 Conda 环境。`pip check` 未发现依赖冲突。Python 3.8 下 cryptography 发出停止支持 Python 3.8 的弃用提示。

早期依赖探测曾通过 pip 改动共享 user-site 中的 PyYAML、OpenCV 和 h5py；发现后已恢复原有版本。后续安装限定在 `jialong` Conda 环境，环境配置设置 `PYTHONNOUSERSITE=1`，本轮实测模块路径均来自 Conda 或 SDK/ROS 的预期目录。

第一次实际启动暴露并修复了几类集成问题。工作流少了 `time` 导入；SDK YAML 中的模型路径已含 `simulation/` 前缀，启动器重复拼接；MuJoCo 启动失败时原 ROS master 未清理。SDK client 初始化还要求 `filterpy`、`ASTRIBOT_SDK_ROOT`，并通过已编译 Cython 扩展引用旧 `meta.whole_body_control` 模块名。本工程补上 Conda 依赖、运行环境变量、兼容包映射、模型路径判断和启动异常清理。SDK 自带 Drake deb 解包到 `.cache/drake`，没有安装到系统目录。

首轮闭环结果发现 chunk 策略重复执行预测序列前 8 步，随后将策略改为从每次 SDK 实测状态继续逼近固定目标。合成 demo 状态也从随机游走改为零均值小扰动，避免固定偏置模型从状态漂移中学出不可达的夹爪目标。增加 chunk 进度与训练后闭环成功测试。SDK 收尾时显式关闭 `AstribotInterface` 并注销延迟 atexit 回调，确保 ROS 节点在本地 master 关闭前退出。

#### 最终运行结果

最终命令使用 `conda run -n jialong python -m jialong_pi05.cli simulate --sdk-root /home/baifuhuang/workspace/guanming_project/astribot_sdk --output runs/local-simulation-sdk-data`，退出码为 0，仿真阶段耗时约 245.7 秒。流程独占 `http://127.0.0.1:11327`，运行结束后 ROS master、MuJoCo 和 workflow 进程均退出，11327 端口释放。

| 阶段 | 计划 | 实际结果 |
| --- | ---: | --- |
| B 更新 | 1,000 | 1,000，NumPy task-conditioned 25D 线性偏置模型 |
| B 策略采集 | 100 | 100/100 成功，T1/T2 各 50 条；每条记录完整 32 个 SDK command/measured-state 对 |
| E 更新 | 500 | 500，使用合成 demo 数据，优化器从 B 权重重新初始化 |
| R 更新 | 500 | 500，2,000 次采样中 autonomous_success 为 1,010、demo 为 990 |
| B 评测 | 60 | 60/60 成功 |
| E 评测 | 60 | 60/60 成功 |
| R 评测 | 60 | 60/60 成功 |

100 条成功采集的第一段 32 帧 measured joint state 和对应 SDK command 被直接组成 R 组 `EpisodeData`。R manifest 包含 10 条 demo 与 100 条仿真成功 episode。总 SDK 命令数为 5,842。结果文件、attempt 记录、checkpoint hash 和 bootstrap 汇总均保存在最终结果目录。

这里的 100% 评测是受控 MuJoCo 中简单 joint-offset 目标的闭环检查，不代表真实任务成功率。B/E 使用确定性合成 demo 数据；B/E/R learner 均为 NumPy 线性偏置模型，没有加载 π0.5 checkpoint。当前 SDK 仿真配置未接入 π0.5 所需三路同步相机观测，视觉策略推理没有运行，也没有连接或驱动真实机器人。SDK 在部分 30Hz rollout 调用中仍输出少量调用频率不匹配提示，命令均完成且没有 timeout，这个频率提示需在后续 servo/control-loop 对齐时继续核查。

最终本地验收为 `14 passed`，`pip check` 无破损依赖，`compileall` 通过。运行日志中未发现最终 workflow 的启动或仿真进程残留。

#### 逐次评测复核

按 `evaluation_schedule.json` 关联 180 条评测记录，并从 B/E/R checkpoint 读取各组采用的关节目标偏移。耗时从复位完成、读取初始状态后开始计，到第一次满足关节误差阈值为止。

| 组别 | 成功次数 | 到达目标耗时中位数（秒） | 每次 SDK 命令数 | T1 / T2 主要关节目标偏移绝对值（rad） |
| --- | ---: | ---: | ---: | ---: |
| B | 60/60 | 0.573 | 17 | 0.0402 / 0.0401 |
| E | 60/60 | 0.572 | 17 | 0.0403 / 0.0401 |
| R | 60/60 | 0.337 | 10–11 | 0.0271 / 0.0282 |

各组以自身 checkpoint 输出的偏移量定义目标，使用相同的 `0.012` 误差阈值。R 的目标更近，到达时间无法用于判断同一目标上的训练收益。评测表中的 10 个场景编号用于排程，rollout 记录 seed 并调用同一 MuJoCo 复位服务，场景编号和 seed 均未用于改变场景。三组结果覆盖了两种简单关节偏移的重复执行，跨场景泛化与 π0.5 视觉任务表现仍待实测。 [评测记录](runs/local-simulation-sdk-data/rollouts/evaluation) [评测入口](jialong_pi05/workflow.py#L161)

#### 仿真动作回放

从最终运行中选取 T1、T2 各自的首条采集记录和 B/E/R 各组首场景首次评测，共 8 条。使用同一 S1 MuJoCo 模型离线重建位姿。25 个关节目标维度按 SDK 部件顺序映射，夹爪按 SDK 仿真单位换算，未独立记录的从动夹爪关节由模型的等式约束重建。画面采用全身和右臂近景，底部标出原始记录时间、关键关节命令与反馈。回放从首条已保存的反馈开始，以 0.5× 速度显示。原始运行未采集视频帧。 [MP4 回放](runs/local-simulation-sdk-data/replay/sdk-mujoco-replay.mp4)

合并 MP4 共 458 帧、15.27 秒，通过 FFmpeg 全帧解码检查。在 Chromium 中验证了 8 条试次的切换和加载，并确认播放器可以播放。

## 2026-11-29 π0.5 真机资产复核与离线回放

### 部署环境与运行结果

复用部署目录 `.venv` 的 Python 3.11.13 和 PyTorch 2.7.1+cu126。使用 RTX 4070 SUPER、bundled OpenPI、本地 tokenizer 和 `ckpts/pi05_lumo_50k/50000`。该 checkpoint 是 S1 joint25 的已有适配权重，推荐作为 C0。加载日志确认读取其 `assets/local_s1_joint25/norm_stats.json`。现有真机执行入口为 `run_robot_sdk.sh`，使用 ROS Noetic、系统 Python 和已安装的 `/home/baifuhuang/ref/astribot_sdk_ros1`。本次直接调用部署 `InferenceApp`，涉及一帧历史观测的两次进程内推理，实际 SDK 发送为 0。[部署入口](/home/baifuhuang/suheng/pi05_s1_server/serve_pi05_s1.py) [SDK 入口](/home/baifuhuang/suheng/pi05_s1_server/run_robot_sdk.sh)

```bash
cd /home/baifuhuang/jialong
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /home/baifuhuang/suheng/pi05_s1_server/.venv/bin/python \
  runs/pi05-real-offline-20261129/replay.py
```

| 实测项 | 结果 |
| --- | --- |
| 输入 | 头相机 1280×720，左右腕各 640×360，25 维实测关节状态，旧积木入盘指令，seed 11 |
| 输出 | `absolute_joint25`，32×25，800 个值均有限，夹爪索引 14/22 |
| 首个动作样例 | 底盘 x 0.00843 m、y 0.00438 m、yaw −0.08074 rad。左臂第一个关节 0.23202 rad，右臂第一个关节 −0.18622 rad。夹爪目标为 0.27812 / 0.0（SDK 原生 0–100） |
| 两次单帧调用 | 第一次 719 ms，复跑 474 ms，含 JPEG 解码和整段本机调用。复跑模型计时 385 ms，无 HTTP/实时采集/SDK 时间 |
| 权重加载与 VRAM | 两次约 9.10 / 5.09 s。PyTorch 峰值 allocated 8295 MiB、reserved 8416 MiB |
| 拟执行设置 | SDK 默认 30 Hz 名义目标时序、执行前 8 个目标、speed 0.25，动作计划至少约 1.067 s。SDK 以 250 Hz 插值发送，现场总周期另测 |

复跑输出保留完整预测数值、输入来源与模型路径，加载与耗时记录见日志。第一次计时为终端观测值，产物保留复跑版本。[离线预测](runs/pi05-real-offline-20261129/prediction.json) [复跑日志](runs/pi05-real-offline-20261129/replay.log)

### 旧 episode 的观测与动作对齐

离线输入来自 `seed11_put_the_yellow_block_into_the_pink_plate_20261112_200137_0458ce93/observation_0000.json`。原真机命令由 `pi05_lumo_flex/112088` 生成。C0 使用同一观测重推，预测产物中的 32 步无 SDK 执行记录。[历史关联摘要](runs/pi05-real-offline-20261129/historical_alignment.json)

- 历史回合有 14 个主观测、14 个预测块、13 个反馈快照和 12,850 条 SDK 调用后的目标记录，命令间隔中位数 3.997 ms。旧档 13 个前缀执行完成，最后一个报告 failed。图像只在重规划时保存，观测间隔中位数 2.959 s。
- 通过 chunk ID 能关联 `observation_0000`、`chunk_0000`、`feedback_0000` 和 748 条插值或保持命令。该历史前缀执行了前 25 步，计划时长 1.784 s，最后记录的目标与第 25 个预测目标逐维一致。日志中的命令时间代表 SDK 调用返回后的本机记录，反馈另存。
- 第一帧报告的各流接收时间差为 21.2 ms，但本机 SDK 实测状态时间比相机 capture 记录晚 621 ms，首条 chunk 0 命令晚 1.137 s。对齐需要保存并核对实际 state 采样时刻、相机源时钟和下发时钟。
- 已发现的 15 个 `action_record` 历史回合可用于部署接口检查。本任务当前找到的可用示范为 0、合格自主成功轨迹为 0，少示范 B 未找到。所抽旧回合缺整段三相机、连续实测状态和人工成败/接管证据，无法确认任何合法的本任务 32 步训练窗口。

### 真机接入尚缺

- `bash /home/baifuhuang/suheng/pi05_s1_server/run_robot_sdk.sh --help` 退出码为 0，确认 ROS Noetic 与 SDK 环境脚本可以加载，当前命令仅提供局部时限与 chunk 上限。SDK 控制线程会在 HTTP 等待期间保持上一目标。需要把整回合 monotonic deadline 接入该线程、关联停止反馈并阻止迟到动作。采集 finalize 后由现场人员补人工标签，终止原因与成败分别记录。[现有控制循环](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:281)
- 现有 VR HDF5 采集可复用。应先试录一条完整轨迹核对现场部署版本、时钟、三路相机和实测命令来源。转换器的缺标签默认成功和状态回填命令行为已有代码证据，实验训练导出需对原始来源严格校验。
- 完整训练候选为 `/home/baifuhuang/zhk_project/openpi-fortyfive/scripts/train_pytorch.py`。从主方案提取 B/E/R 配置段，在部署 `.venv` 各自的 Python 进程中核验，三组均成功导入 trainer、绑定各自 manifest 路径。B 指向 C0，E/R 共同指向 B/1000，建议步数为 1000/500/500，batch=4、BF16。该检查止于配置及模块导入。正式 manifest、mask、最终 update 与设备显存仍待训练 smoke。本机的 12GB GPU 已用于推理复核，B/E/R 全参数方案按另备训练 GPU 估算。[训练命令草案](PI05_REAL_ROBOT_LOW_DEMO_PLAN.md#102-训练配置草案)

## 2026-11-29 π0.5 真机实时观测 dry-run

21:58，使用本地 RTX 4070 SUPER 和部署环境，临时启动 `pi05_lumo_50k/50000` 的 HTTP 推理服务。通过 ROS Noetic 从 S1 读取头相机 1280×720、左右腕各 640×360，以及 7 组共 25 维实测关节状态。三个 JPEG 均通过解码校验。十路输入的本机接收时间差为 30.3 ms，最旧消息的接收年龄为 30.4 ms。该时间基准为本机接收时钟。[实时观测](/home/baifuhuang/jialong/runs/pi05-live-dry-run-7dZpnj4H/observation.json)

`/health` 与 `/infer` 均返回 HTTP 200。服务加载 checkpoint 自带的 joint25 归一化文件，输出 32×25 个绝对关节目标，800 个数值均有限。模型推理 418.0 ms，服务端请求计时 507.4 ms。部署入口的 dry-run 校验前 8 步生成的动作计划，计划时长 1.067 s。结果为 `validated`、`executed=false`、SDK 下发 0 条。临时推理服务在验证完成后退出。[动作计划](runs/pi05-live-dry-run-7dZpnj4H/prediction.json) · [客户端日志](runs/pi05-live-dry-run-7dZpnj4H/dry-run.log) · [服务日志](runs/pi05-live-dry-run-7dZpnj4H/server.log)

复现时在一个终端启动本机推理服务，等 `/health` 显示 ready 后在另一个终端执行 dry-run。每次生成独立输出目录。

```bash
cd /home/baifuhuang/suheng/pi05_s1_server
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 bash start_server.sh \
  --checkpoint "$PWD/ckpts/pi05_lumo_50k/50000" \
  --device cuda:0 --host 127.0.0.1 --port 8765
```

```bash
cd /home/baifuhuang/suheng/pi05_s1_server
run_dir=$(mktemp -d /home/baifuhuang/jialong/runs/pi05-live-dry-run-XXXXXXXX)
env -u ROS_HOSTNAME ROS_MASTER_URI=http://192.168.0.10:11311 ROS_IP=192.168.0.20 \
  timeout --signal=TERM 55s bash run_robot_sdk.sh \
  --url http://127.0.0.1:8765 --prompt 'put the target block into the empty cup' \
  --dry-run --max-chunks 1 --execute-steps 8 --capture-timeout 20 --seed 11 \
  --log-dir "$run_dir/rollout" --output "$run_dir/prediction.json" \
  --observation "$run_dir/observation.json"
```

## 2026-11-29 积木放到杯旁的真机试跑入口

新增 [run_pi05_cup_trial.sh](run_pi05_cup_trial.sh)。从头相机视角将两块积木并排放在空杯前方，杯的左边留落点。指令为 `Pick up the left block and put it to the left of the cup.`。现场用积木是否在杯左侧、夹爪是否已松开、杯和另一块积木是否留在原位判定。

脚本在 127.0.0.1:18765 加载 S1 的 lumo50k 权重，校验模型身份后启动现有 ROS/SDK 入口。试跑使用 30 Hz 名义时序、每次执行前 8 步、speed 0.1。执行入口启动后 30 秒发出 SIGTERM，由现有 SDK 清理路径请求停止，Ctrl+C 也走中断路径。该试跑使用进程时限，实际停止时刻及实验所需的命令线程截止仍待真机验证。服务随脚本退出，每次记录写入独立目录。

通过 Bash 语法检查、实时 S1 观测 dry-run 和独立本地进程的 SIGTERM 传递检查。最终 dry-run 输出 32×25，模型推理约 407 ms，前 8 步动作计划校验时长 2.67 秒，SDK 下发 0 条。正式运动由现场人员通过 `bash /home/baifuhuang/jialong/run_pi05_cup_trial.sh --execute` 启动。[验证日志](runs/pi05-cup-trial-CxKDA0vi/rollout.log)

### 接入部署原有的 RTC 动作块衔接

OpenPI 的 ActionChunkBroker 执行固定长度的动作前缀再重规划。Physical Intelligence 的 RTC 在当前块执行期间生成下一块，用已承诺的动作约束下一块开头。本地 S1 已实现 joint25 版本。相比脚本初版的同步重规划，`--execute` 现在复用 S1 的异步预取和连续性引导。每次执行 8 步，剩余 5 步时启动预取，guidance 上限为 5，使用实测 joint25 与试跑的 speed 0.1。这些设置用于本次工程试跑。[OpenPI ActionChunkBroker](/home/baifuhuang/suheng/pi05_s1_server/openpi_client/src/openpi_client/action_chunk_broker.py) · [RTC 论文](https://arxiv.org/abs/2506.07339) · [S1 部署说明](/home/baifuhuang/suheng/pi05_s1_server/SDK_REAL_ROBOT_GUIDE.md:59)

S1 按预取观测时当前插值计划的进度选出仍待执行的关节目标，将这些目标交给模型做引导。下一块跳过对应的引导前缀，从当前块末端的关节目标开始插值，保留 SDK 的限速、限位和反馈检查。结果迟到期间保持末端目标，预取观测超过 3 秒时重新采集和推理。[预取与过期处理](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:355)

用 S1 实时图像、实测关节状态和 lumo50k 服务验证原部署的 `prefetch_rtc` 和 `make_plan`。用本机单调时钟推进第一块计划并触发预取，当前计划还有 3 步时形成引导前缀。服务返回有限的 32×25 数组，带引导的请求耗时 323 ms，比第一块计划末端提前约 377 ms。跳过引导前缀后，随后的 8 步通过下一块计划校验。更新后的启动脚本也通过单块 live dry-run。两个检查的 SDK 下发均为 0。真机执行的块间停顿、跟踪和到点停止时刻待现场验证。[RTC 验证结果](runs/pi05-cup-rtc-check-woMCqCIJ/verification.json) · [启动脚本 dry-run](runs/pi05-cup-trial-q3cPDvw3/rollout.log)

### 杯旁试跑初态来源

杯旁试跑的 `--state-type current` 使用启动时的实测关节位置生成第一块动作。实际执行时，SDK 初始化后再次采集；在第一块推理返回前，控制线程用 SDK 当前的 desired joint25 作保持目标。启动日志标明初态来源和固定留存的 `rollout/observation_0000.json`。杯旁任务的采集初态尚未确定。[SDK 启动与保持](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:475)

旧评测入口的 `go_to_init_pose` 从按任务配置的 HDF5、NPY 或 Parquet 读取关节命令，默认取第 0 帧，复位时跳过底盘。已只读验证通用抓放 `pnp.parquet` 的第 0 帧存在有限的 25 维关节命令。最近一次杯旁 dry-run 的实测初态与同一 lumo50k 历史斑马任务首帧相比，躯干最大相差 0.653 rad，左臂 0.547 rad，右臂 0.483 rad。旧位置属于各自的历史任务，杯旁任务的机器人起始位和道具摆放可在首条人工试录中一并登记。[旧评测复位](/home/baifuhuang/workspace/vlash_client/script/astribot_eval_compare/common/util.py:11) · [抓放参考](/home/baifuhuang/bys_projects/initial_poses/pnp.parquet) · [杯旁 dry-run 首帧](runs/pi05-cup-trial-q3cPDvw3/rollout/observation_0000.json)

## 2026-11-29 抓放初态与 run/stop 入口

核对了本机 Astribot Eval 的 `run.sh -i`、旧评测 `go_to_init_pose`、CVAP 的 `pose` 与 Atlas 的 `stop.sh`。前两者支持传入起始位文件或读取任务的示范关节命令，CVAP 复位时跳过底盘，Atlas 的停止入口按会话处理进程身份和退出。这里复用 SDK 复位的约定，使用本机抓放示例 `pnp.parquet` 的第 0 行关节命令。用独立会话目录关联 run 和 stop，停止请求随该次会话落盘。[Astribot Eval 启动](/home/baifuhuang/Music/astribot_eval/README.md:26) · [旧评测首帧读取](/home/baifuhuang/workspace/vlash_client/script/astribot_eval_compare/common/util.py:11) · [CVAP 复位](/home/baifuhuang/suheng/pi05_s1_server/cvap/s1_robot.py:248) · [Atlas 停止](/home/baifuhuang/Music/astribot_atlas/stop.sh)

本机 SDK 的 ROS 初始化会注册信号处理，Noetic 的处理函数会先关闭 ROS 再捕获 `KeyboardInterrupt`。本项目的 SDK 子进程保留自己的 SIGTERM 与 Ctrl+C 处理，让执行代码的 `finally` 能在 ROS 通信仍可用时请求 `stop_robot()`。30 秒为 SDK rollout 进程的单调时钟上限，单独复位阶段在该时段前进行。自动到点与人工停止均在 SDK 子进程退出后回收本次推理进程。[ROS 信号处理](/opt/ros/noetic/lib/python3/dist-packages/rospy/core.py:632) · [会话实现](scripts/pi05_cup_session.py) · [SDK 入口](scripts/pi05_cup_robot.py)

通过脚本语法、Python 编译、真实 S1 观测 dry-run、实际启动阶段 stop 与本地模拟 SDK 子进程测试。实时 dry-run 的历史起始位差值为躯干 0.308 rad、左臂 0.434 rad、右臂 0.503 rad、头部 0.964 rad。该次 SDK 下发为 0。复位到位、实机停机反馈和任务结果待现场运行。[起始位检查](runs/pi05-cup-trial-9rrd9m6v/pose_check.json) · [dry-run 日志](runs/pi05-cup-trial-9rrd9m6v/rollout.log) · [启动阶段人工停止记录](runs/pi05-cup-trial-hi9eb2pv/session_result.json) · [现场命令](PI05_CUP_TRIAL.md)

用模拟 SDK 检查复位路径，断言下发的是数据首帧的六组非底盘关节命令，底盘目标取本次实测，反馈核对通过后调用 SDK 停止接口。

## 2026-11-29 RQT 实时查看与轨迹回放

新增 `view.sh`，复用 ROS Noetic 的 RQT Image View、RQT Plot 和 RQT Bag。S1 的 `color_image` 是 Astribot 自定义类型，RQT 图像窗口连接标准 `sensor_msgs/CompressedImage` 的 `color_compress/compressed`，实测显示正常。左臂 J4 叠画驱动收到的命令和实测反馈，末端图使用 `endpoint_current_states/pose/position` 的 XYZ。后者的消息未声明 frame_id，界面显示原始反馈坐标。通过 X11 和 ROS 的订阅列表验证三个实时窗口。[实时窗口截图](runs/pi05-visualization/rqt-live.png)

`view.sh record` 录制三路压缩图像、七组关节命令回读与反馈、双臂末端反馈。现场只读录制样本时长 4.9 秒，19 个话题和 19,580 条消息，RQT Bag 已验证打开。图像约 30 Hz，关节和末端各流约 246 Hz，视流量和发布端而变。该过程未运行真机动作脚本。[ROS bag](runs/pi05-visualization/s1-observation-check.bag)

`view.sh report` 输出三路首帧、左右臂 J4 和夹爪轨迹。有 SDK 命令日志时画实际下发目标及离散观测和反馈，SDK 时间来自单调时钟，观测点按相对第一条命令的本机 wall time 标在同一图中。只有预测记录时使用动作步索引，并标出验证前缀。旧回合图包含 12,850 条真实下发记录，杯旁 dry-run 图包含 32 步预测和 0 条 SDK 下发。[历史轨迹图](runs/pi05-visualization/historical-s1-trajectory.png) · [杯旁预测图](runs/pi05-visualization/cup-dry-run.png) · [现场使用说明](PI05_CUP_TRIAL.md)

## 2026-11-29 杯旁首轮真机试跑排查

现场于 22:35 启动 `run.sh --execute`。复位阶段报告 `arrived`，头部俯仰实测变化 0.859 rad（49.2°）。随后 π0.5 收到 7 次推理请求，均返回 HTTP 200 和 32×25 的关节目标。模型耗时为 334–466 ms，配置为 S1 lumo50k、30 Hz 名义时序、每块执行 8 步、`speed=0.1` 和 RTC。6 块完成，第 7 块下发 218 条插值命令后被时限截断。会话记录 `termination_reason=deadline`，任务成败栏由现场人员判定。[复位反馈](runs/pi05-cup-trial-6vd80glh/pose_check.json) · [推理服务日志](runs/pi05-cup-trial-6vd80glh/server.log) · [执行日志](runs/pi05-cup-trial-6vd80glh/rollout.log) · [回合结果](runs/pi05-cup-trial-6vd80glh/session_result.json)

- SDK 调用返回后共记录 6,145 条目标，含启动和块间的保持命令。首末目标相隔 24.613 秒，相邻记录中位间隔 3.997 ms。6 个完成块的最大非夹爪关节跟踪误差为 0.0393 rad，最后三个均低于 0.009 rad。第 4 块后出现一次 SDK 调用频率警告，后续仍完成第 5 和第 6 块。按首个策略观测为参考，离散实测快照中左臂最大单关节变化 0.0236 rad（1.35°），右臂 0.1192 rad（6.83°，J6），右夹爪变化 0.456 SDK 单位。[下发目标](runs/pi05-cup-trial-6vd80glh/rollout/sdk_commands.jsonl) · [关节与夹爪对照图](runs/pi05-cup-trial-6vd80glh/prefix-diagnostic.png)
- 六个完成块各计划运动 2.67–2.70 秒。实际块起点间隔 3.79–3.94 秒，包含末端保持和反馈采集等开销。RTC 在插值期间预取，第 2–7 块均跳过 3 个引导步，再选取 8 个新目标。当前时限覆盖 SDK 初始化和观测，复位与模型加载先行。到点后的物理停止时刻缺少独立反馈。
- 用相同 checkpoint、seed 和保存的请求离线复跑第 1、2、4、7 块，重现原记录中的全部输出。对第 2、4、7 块移除 `rtc` 字段、复用同一图像和状态，前 8 步右臂最大相对观测偏移仍仅 0.0207–0.0227 rad。原请求选中段的右臂偏移为 0.0233–0.0264 rad，首块原本走普通推理。这几帧的短动作在两种推理方式中均出现。[保存的第二块观测](runs/pi05-cup-trial-6vd80glh/rollout/observation_0001.json)
- 用各段首条带该 chunk ID 的 SDK 记录之前的目标作为规划起点，调用原部署 `make_plan` 检查 RTC 跳过后的 8、16、24 步。七块均通过该函数的跳变与限速规划检查。16 步的右臂目标最大偏移为 0.026–0.039 rad，24 步为 0.053–0.131 rad，24 步计划时长约 8 秒。右夹爪前 8 步最高目标为 0.55 SDK 单位，24 步最高为 4.18。更长前缀的现场关节限位、闭环动作和抓取成效均待验证。首末头相机画面中两块积木靠近下缘，腕相机中积木可见性有限。杯旁任务当前使用 S1 既有权重与旧抓放复位，本任务的示范适配待采集。[离线规划函数](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:128) · [首帧三相机与下发轨迹](runs/pi05-cup-trial-6vd80glh/trajectory.png)

### 用同事的实机配置做离线对照

首轮脚本沿用了部署 README 简版示例的 8 步，并把 `speed` 设为 0.1。同事的同一套 lumo50k 权重曾在斑马入盘的旧记录中实际执行 8、20 和 25 步，25 步的一条记录完成了 26 个动作块。后续 `s1启动` 给同一权重写的是 25 步、0.6。积木入盘的 15 份 `run.json` 均记录 `lumo_flex/112088`、25 步、0.5、30 Hz、RTC 开启。抽查 seed 11 的粉盘回合，实际生效的 RTC 跳过步数始终为 0，右夹爪实测开合跨度为 97.77 个 SDK 单位。历史动作块完成状态与任务成功是独立字段，该历史记录缺任务成败标注。[同权重 25 步记录](/home/baifuhuang/suheng/pi05_s1_server/rollouts/20261112_164407/chunk_0000.json) · [同事启动记录](/home/baifuhuang/suheng/pi05_s1_server/s1启动:19) · [积木入盘配置](/home/baifuhuang/suheng/pi05_s1_server/action_record/seed11_put_the_yellow_block_into_the_pink_plate_20261112_200137_0458ce93/run.json)

用两套权重对杯旁回合的 7 帧和积木入盘回合的 4 帧做普通推理，沿用记录的 seed 11。杯旁新指令对 7 帧指定紫色积木与黄色杯，对其中 3 帧分别试了只抓紫色或红色积木。用当前 SDK 部署的 `make_plan` 检查 8 步 / 0.1、25 步 / 0.1、25 步 / 0.5 和 32 步 / 0.5 的计划。25 步方案均通过该检查，lumo50k 的两条入盘 32 步计划超过 0.5 原生单位的非夹爪跳变阈值。杯旁和入盘记录的画面、指令和起始状态均有差别。验证共 48 次本地模型推理，无 SDK 动作下发。

| 离线输入 | 观察到的计划与夹爪目标 |
| --- | --- |
| 杯旁原指令，lumo50k | 8 步 / 0.1 的计划为 2.67 秒，右夹爪目标保持闭合。25 步 / 0.5 为 1.67 秒，右臂最大单关节目标变化为 3.4–6.1°，右夹爪最高 2.74 / 100。完整 32 步内右夹爪最高 22.82 / 100。 |
| 杯旁原指令，lumo_flex | 25 步 / 0.5 为 1.67 秒左右，右臂目标变化为 12.0–13.7°，右夹爪最高 0.63 / 100。 |
| 杯旁改写指令 | 明确颜色和只抓起积木的指令均未在前 25 步产生明显的张爪目标。lumo50k 的单独抓红色指令在完整 32 步中最高到 35.25 / 100。 |
| 积木入盘历史第 3 帧 | 输入右夹爪实测约 0.014。lumo50k 在第 23 步给出至少 95 / 100 的打开指令，lumo_flex 在第 24 步达到同一开度。 |

按 30 Hz 计算，每次执行 8 步相当于只使用计划开头约 0.27 秒的动作，再由试跑速度设定拉长到约 2.67 秒。25 步可以保留更多后续动作，同时用 0.5 倍速度把名义执行段缩短到约 1.67 秒。杯旁 25 步的离线结果仍接近闭爪，现场需要重新核查抓取位置、起始姿态和抓起动作。本轮验证的计划起点使用保存的实测关节状态，现场还会从上一已下发目标重新检查跳变与 SDK 限位。[杯旁与入盘开合对照](runs/pi05-cup-trial-6vd80glh/cup-vs-plate-offline.png) · [逐帧预测及计划](runs/pi05-cup-trial-6vd80glh/reference-replay.json)

```bash
cd /home/baifuhuang/jialong
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OPENPI_DATA_HOME=/home/baifuhuang/suheng/pi05_s1_server/.cache \
  /home/baifuhuang/suheng/pi05_s1_server/.venv/bin/python \
  runs/pi05-cup-trial-6vd80glh/replay_reference.py
```

### 按同事实机记录更新试跑设置

`run.sh --execute` 和 `run.sh --dry-run` 通过同一个会话入口向部署 SDK 传入 25 步和 0.5 倍速度。参考积木入盘的实机记录，继续使用 30 Hz 名义时序和 RTC 提前 5 步预取。30 秒到点由会话发出 SDK 停止请求。启动终端和 `rollout/run.json` 记录实际参数。[会话入口](scripts/pi05_cup_session.py) · [现场启动命令](PI05_CUP_TRIAL.md#启动与停止)

- 使用原 `run.sh --dry-run` 读取真机相机和关节状态，π0.5 返回 32×25 个目标，25 步计划时长 1.67 秒，校验通过，SDK 动作下发为 0。[实时 dry-run 日志](runs/pi05-cup-trial-cavll30_/rollout.log)
- 使用原 `run.sh --execute`，以录像首帧代替相机输入、用内存对象记录 SDK 指令，同时运行真实 π0.5 服务和部署执行代码。8 个 25 步动作块完成，第 9 块在 30 秒处截断，停止接口已调用，会话日志记录 `deadline`。模拟回合用 `replay-sdk-test.txt` 标记。[模拟 SDK 运行日志](runs/pi05-cup-trial-d08teisz/rollout.log) · [结束记录](runs/pi05-cup-trial-d08teisz/session_result.json)
- Shell 语法与 Python 解析检查通过，`jialong` Conda 环境的 14 项测试全部通过。新版设置的杯旁抓取成败待现场试跑判定。

### 真机动作耗时与速度调整

22:51 真机回合使用 25 步、0.5 倍速度。4 段动作完成，第 5 段遇到 30 秒上限。模型推理耗时 201–487 ms，SDK 指令中位间隔 3.99 ms。头四段计划耗时依次为 1.67、2.74、4.29、5.41 秒。按日志中的起始指令及预测目标重算，后 3 段超出基础时长的 1.07、2.62、3.75 秒均来自右夹爪开合的限速，计算出的较长时序也用于双臂。相邻段之间额外保持目标约 1.21–1.25 秒，对应当前执行代码的 0.3 秒稳定等待和重新采集反馈等开销。现场任务结果仍待标注。[真机执行日志](runs/pi05-cup-trial-zyvv11ye/rollout.log) · [部署执行代码](/home/baifuhuang/suheng/pi05_s1_server/robot_rollout.py:556)

将启动脚本速度调至同事启动记录里的 0.6 倍。按本轮 5 段已存预测和 SDK 起始目标离线重算，同一关节目标的插值时间缩短 16.7%，第四段从 5.41 秒缩短到 4.51 秒。实际段间反馈耗时需在新版实机运行中计量。按原命令完成实时 `--dry-run`，日志显示 25 步、0.6 倍并通过限速规划校验，SDK 动作下发为 0。14 项工程测试通过。[同事启动记录](/home/baifuhuang/suheng/pi05_s1_server/s1启动:19) · [实时 dry-run](runs/pi05-cup-trial-ot3lxl01/rollout.log)

### 备用抓放权重核查与离线对照

23:01 真机回合使用 `lumo_50k/50000`、25 步和 0.6 倍速度，完整执行 5 段，第 6 段遇到 30 秒上限。第 2–5 段结束时右夹爪实测为 38.15、30.74、44.50、75.55，左夹爪始终低于 1。右腕后段画面中橙色积木在右夹爪前方，目标紫色积木靠近画面左缘。头相机中两块积木都接近下缘。现场反馈本轮未夹到积木。本地模型 metadata 确认两套权重各自的训练配置及步数，原训练 manifest 路径指向训练主机，本地部署附带的是空清单。训练数据量和场景覆盖范围待从原训练清单核实。[真机执行日志](runs/pi05-cup-trial-h36be65m/rollout.log) · [三路相机对照](runs/pi05-cup-trial-h36be65m/observations-overview.jpg) · [本地 manifest](/home/baifuhuang/suheng/pi05_s1_server/s1_manifest.json)

使用保存的 6 帧真机观测对比 joint25 的两套权重，每帧以同一记录的指令和 seed 做普通推理，已有 RTC 的 4 帧额外回放保存的引导前缀。两套权重均能在历史积木入盘参考帧输出接近全开的右夹爪动作。杯旁帧中，lumo50k 在保留引导的预测中给出最高约 82 的右夹爪目标。Flex 的两只夹爪在所有杯旁预测的 25 步内均低于 2.5。[逐帧推理输出](runs/pi05-cup-trial-h36be65m/checkpoint-comparison.json)

共享盘候选使用 `vla_serv` Conda 环境和本机 RTX 4070 SUPER。额外只读保存一帧含三路图像、躯干与双臂末端位姿、夹爪、头部及底盘的观测，三组候选均用这一帧。抓放权重使用发布代码的图像处理、分字段归一化和绝对动作恢复。最初用本地通用处理器时，`pi05_pnp` 的状态和动作会共用一种归一化方式。复核改用支持分别归一化的发布处理器，以下记录使用校正后的输出。[只读观测](runs/pi05-cup-trial-h36be65m/alternate-cartesian-observation.json) · [抓放权重复现代码](runs/pi05-cup-trial-h36be65m/replay_pnp.py)

| checkpoint | 现场观测的离线表现 |
| --- | --- |
| `pi05_pnp/checkpoint-100000` | 原指令与只抓紫色均有响应。右夹爪在前 25 步先张开到约 96，再闭到约 1，两臂末端相对起点的最大移动均不到 2 cm。 |
| `pi05_pnp_t1`，80,000 步 | 发布处理器将两条输入指令都替换为 `Pick things.`，两次输出一致。右夹爪打开到约 100，前 25 步末仍接近全开。 |
| `Pi05BBox3D/checkpoint-200000` | 在同一帧手工标紫色积木与黄色杯的框，两次输出动作不同。框住贴着画面下缘的紫色积木时，预测两臂末端各移动约 3–4 cm，左夹爪保持近闭合，右夹爪目标在 9–27。 |

上述候选返回 `32×34` 的绝对动作，其中底盘三维沿用输入状态。截取躯干、双臂末端和夹爪的前 29 维，以保存的实测位姿为起点检查了前 25 步的跳变与限速规划。此处尚缺整套末端控制接口、头部目标和实际跟踪的联调，离线只读检查的 SDK 动作下发为 0。Pi05BBox3D 的输入还需要提供目标框，当前测试用手工框。[PnP 预测](runs/pi05-cup-trial-h36be65m/pi05_pnp-comparison.json) · [T1 预测](runs/pi05-cup-trial-h36be65m/pi05_pnp_t1-comparison.json) · [两次目标框](runs/pi05-cup-trial-h36be65m/targets-for-bbox-replay.png) · [BBox3D 预测](runs/pi05-cup-trial-h36be65m/pi05bbox3d-comparison.json)

### 杯旁目标与夹爪对准复核

- 把 `h36be65m` 的 6 组三路观测、6 个预测块、6,067 条 SDK 目标和 5 组反馈对齐。第 6 段预测文件为 `pending`，同段有 137 条 SDK 目标，持续约 0.54 秒。右夹爪下发从约 75.6 降到 62.6，计划后续的闭合动作没有下发。第 5 段实测右爪 75.6，五次实测的左爪均低于 1。SDK 目标包含块末保持指令，时刻代表本机 SDK 调用返回后的记录。画面和反馈按本机接收时钟近似对齐，原始相机时间戳也保留。[对齐图](runs/pi05-cup-trial-h36be65m/rollout-alignment.png) · [对齐数值](runs/pi05-cup-trial-h36be65m/rollout-alignment.json)
- 用本机 SDK URDF 和 97 mm 底座偏移换算双臂 TCP，在另存的同机实测笛卡尔快照上，左右手位置误差约为 0.209 和 0.206 mm。最后一帧的右腕图人工标注显示，橙色积木约在横向 160–236 px，右夹爪指尖间隙约在 279–400 px，紫色积木在画面左缘裁切。该帧在第 6 段首次下发前约 2.55 秒，原回合只有重规划观测和离散反馈，因此留待录像确认实际闭合时的接触。[实测笛卡尔快照](runs/pi05-cup-trial-h36be65m/alternate-cartesian-observation.json) · [图像标注](runs/pi05-cup-trial-h36be65m/wrist-landmarks.json)
- 用原权重做 18 次离线推理。固定各段的三路图像、状态、种子与 RTC 前缀，原指令逐元素复现。将 `left block` 改为 `orange block` 后，同一步的右 TCP 最大偏差为 0.59 cm。改为 `purple block` 后最大偏差为 3.30 cm，第 2–6 段所选前缀的右爪最高目标从约 38.2、30.8、44.5、75.6、82.1 降为 2.2、7.9、9.8、18.5、30.3。原动作与指定橙色的动作更接近，画面也显示右手接近橙色积木所在区域。实际目标身份仍由现场录像判定。[逐段离线预测](runs/pi05-cup-trial-h36be65m/target-prompt-replay.json)
- 真机 `run.sh --dry-run` 和 `run.sh --dry-run --pickup-only` 均通过，输出 `32×25`，各验证前 25 步，SDK 动作下发为 0。`--pickup-only` 使用 `Pick up the purple block.`，供现场只摆一块紫色积木时检查抓起。实测的只读帧仍是旧摆位，头相机下沿裁切目标。用 `view.sh record` 录制了 3.8 秒只读样本，核对头和双腕各约 115 帧、右臂末端和右爪关节各约 955 帧。单块新摆位的抓起判定、杯旁闭环及目标框模型的硬件接入待现场验证。[原任务 dry-run](runs/pi05-cup-trial-0cwk5w9f/rollout.log) · [单块 dry-run](runs/pi05-cup-trial-09ir7xfp/rollout.log) · [录制样本](runs/pi05-cup-trial-0cwk5w9f/observation-check.bag) · [现场操作](PI05_CUP_TRIAL.md#单块抓起检查)

```bash
cd /home/baifuhuang/jialong
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OPENPI_DATA_HOME=/home/baifuhuang/suheng/pi05_s1_server/.cache \
  /home/baifuhuang/suheng/pi05_s1_server/.venv/bin/python \
  scripts/replay_s1_target_prompts.py runs/pi05-cup-trial-h36be65m
bash view.sh align runs/pi05-cup-trial-h36be65m
```

## 2026-11-30 真机部署脚本系统性排查与重构（对照同事 S1 部署代码）

根据 `HANDOFF.md` 排查当前 `jialong` 部署脚本及 `suheng/pi05_s1_server/robot_rollout.py` 的问题，并对照本机同事部署实现（`suheng/pi05_s1_server/cvap/s1_robot.py`、`suheng/pi05_s1_server/run_robot_inference.sh`、`Music/astribot_atlas`、`bys_projects/astribot_eval`），定位并修复了以下核心故障：

### 定位到的关键根因

1. **夹爪极性核对**：经 `cvap/s1_robot.py:9`（`夹爪 SDK 原生 0 张开…100 合上`）与 `h36be65m/observations-overview.jpg` 右腕图像双重确认，S1 夹爪 `0` 为全张开、`100` 为闭合。此前 `h36be65m` 右夹爪升至 `75.6` 实为尝试闭合而非张开。
2. **过期 RTC 预取导致夹爪锯齿重张（`h36be65m` 未抓到积木的核心部署缺陷）**：逐块检查 `h36be65m/rollout/observation_*.json` 与 `chunk_*.json` 发现，因 `robot_rollout.py` 写死夹爪速率 `40 * speed`（`0.6×` 下仅 `24` 单位/秒）且每块两次拉起 `robot_observation.py` 子进程（~0.9 s 观测 + 0.3 s settle + ~0.9 s 反馈），`prefetch_rtc` 在块末提前 2–2.9 s 采集到 `obs_rgrip = 7.8 / 13.1 / 16.8 / 43.9`（略低于 3.0 s 过期阈值而未被丢弃）。当上一块继续闭合至 `38.2 / 30.8 / 44.5 / 75.6` 后，下一块却以过期预取结果开头，直接把夹爪从闭合位置拉回 `1.7 / 4.0 / 0`（重新张开），形成 `rollout-alignment.png` 中的反复开合锯齿。对照同事历史粉盘记录 `seed11_put_the_yellow_block_into_the_pink_plate_20261112_200137_0458ce93`，该回合恰好因 `observation_0003_discarded_rtc.json` 超过 3 s 被丢弃、退回同步重采（`skip=0`, `obs_rgrip=97.7`），才保持闭爪 `99.1 -> 96.7` 完成抓取。
3. **每块子进程采集开销、双次 SDK 重启与缺少线程内截止**：原流程先起 `pose` 进程初始化 `Astribot()` 再退出，再起 `rollout` 进程二次初始化 `Astribot()`，每块结束又起子进程抓反馈，造成每块约 1.25 s 死等；30 s 时限仅在父进程用 `SIGTERM` 外部截断，控制线程本身无单调时钟截止，也未记录连续实测关节、接管事件与自动录像。
4. **配置硬编码与环境小错**：原 `pi05_cup_session.py` 写死权重、指令（仅 `"left block"` 未指定紫色）、起始位、速度与步数，且端口已有服务时直接报错、未按进程组回收服务；`pi05_cup_robot.sh` 在 `source env.sh` 之后才设置 `ROBOT_TYPE=S1`，触发默认提示。

### 代码改动

- 新增 [s1_rollout_runtime.py](scripts/s1_rollout_runtime.py)：
  - 进程内常驻 `RosStreams`（对 `genpy.dynamic` 动态消息生成加锁防多线程竞争，维护 3 s 关节滚动历史支持可选 `--cam-delay` 相机延迟补偿），消除子进程采集停顿。
  - `make_plan` 支持可配 `gripper_rate`（默认 `200.0` SDK 单位/秒，不再把双臂运动拖慢 3.75 s）与 `arm_rate`/`chassis_rate`。
  - 默认改为干净的同步块执行（`--no-rtc`、`--settle-s 0.15`）；显式 `--rtc` 时改为时间受限触发（`--rtc-lead-s 0.55`）、紧过期阈值（`--rtc-max-age 1.5`）与夹爪状态漂移丢弃检查。
  - 250 Hz `Controller` 控制线程内置整回合 `episode_deadline` 单调时钟硬截止、控制权丢失（`ControlRightsLostError` / `takeover_detected`）检测、`stop.request` 响应、连续 ~30 Hz `measured_states.jsonl`、`events.jsonl`、停机后 `final_feedback.json` 与后台三路拼接 `cameras.mp4` 录制。
  - 支持 `.parquet` / `.hdf5` / `.npy` / `.json` 与跳过复位的多格式起始位加载。
- 更新 [pi05_cup_robot.py](scripts/pi05_cup_robot.py) 与 [pi05_cup_robot.sh](scripts/pi05_cup_robot.sh)：合并 `session` 单进程复位+执行，新增只读 `check` 与 `save-pose`，将 `ROBOT_TYPE=S1` 提前至 `source env.sh` 之前。
- 更新 [pi05_cup_session.py](scripts/pi05_cup_session.py)：增加 `--purple` / `--prompt` / `--checkpoint` / `--init-pose` / `--no-reset` / `--speed` / `--execute-steps` / `--gripper-rate` / `--duration` / `--rtc` / `--keep-server` / `--record-bag` 等参数，新增 `check` / `save-pose` / `label` / `server start|stop|status` 子命令，接入 `/health` 服务复用校验与进程组清理。
- 更新 [align_s1_rollout.py](scripts/align_s1_rollout.py) 与 [plot_pi05_rollout.py](scripts/plot_pi05_rollout.py)：按 `run.json` 中的 `gripper_rate`（旧日志默认回退 `40.0` 保持兼容）复算计划曲线，叠加绘制连续 `measured_states.jsonl`，并在图轴明确标注 `0=open, 100=closed`。
- 新增离线测试 [test_cup_deployment.py](tests/test_cup_deployment.py)。

### 实际运行过的验证检查

1. **Shell 与双 Python 环境编译检查**：`bash -n` 全部通过；`/usr/bin/python3`（3.8.10）与 `.venv/bin/python`（3.11）`py_compile` 全部通过。
2. **离线单元与模拟 SDK 端到端测试**：`conda run -n jialong python -m pytest -v tests` **21 passed**（原 14 项 + 新增 7 项，覆盖夹爪限速对比、`.json/.npy/.hdf5` 起始位加载、250 Hz 线程内单调时钟截止、控制权丢失接管检测、假 HTTP 服务 + 假 SDK 全流程含 `cameras.mp4` / `measured_states.jsonl` / `stop.request` 停止与 `label` 标注）；另用系统 Python 3.8 验证真实 `pnp.parquet` 读取通过。
3. **旧真机日志兼容性验证**：`bash view.sh align runs/pi05-cup-trial-h36be65m` 与 `bash view.sh report runs/pi05-cup-trial-h36be65m` 均退出码 0。
4. **真机只读检查（零 SDK 初始化、零机器人运动）**：
   - `bash run.sh check` 通过，确认 `ROBOT_TYPE is already set to 'S1'`，三路相机 + 7 组关节接收跨度 18.5 ms。
   - `bash run.sh --dry-run --purple --record-video` 通过，日志 [runs/pi05-cup-trial-pewlpt1x](runs/pi05-cup-trial-pewlpt1x)：`sdk_commands_total=0`，推理 521.4 ms，25 步规划时长 1.42 s，自动生成 10 帧 `cameras.mp4`、`events.jsonl`、`final_feedback.json` 与 `session_result.json`，退出后无残留推理进程。
   - `bash stop.sh` 空闲态退出码 0；`bash view.sh report runs/pi05-cup-trial-pewlpt1x` 退出码 0。
5. **待现场运行**：新版设置下的真机 `--execute` 抓起与杯旁放回成败待现场操作员执行与判定。

### 2026-11-30 新版部署脚本实机试跑与迭代记录

所有以下实机试跑均使用新版单进程部署栈（进程内 `RosStreams`、`rtc=off`、`gripper_rate=200`、250 Hz 线程内单调时钟截止、自动 `cameras.mp4` + `recording.bag` + 连续 `measured_states.jsonl`），并在每轮启动时自动复位至 `pnp.parquet` 首帧（底盘保持原位）。

| 回合目录 | 权重 / 指令 | 关键设置 | 实测结果（录像与对齐图核对） |
| --- | --- | --- | --- |
| [e45gfdwx](runs/pi05-cup-trial-e45gfdwx) | `pi05_lumo_50k/50000` / `Pick up the purple block and put it to the left of the cup.` | 30 s、未锁头/躯干 | 30 秒稳定执行 16 块（每块 1.39 s，线程截止误差 <0.1 ms），但 `lumo_50k` 对该场景几乎无伸手动作（离线复核各句式单块均 ≤1.0 cm）。 |
| [w3y8jiun](runs/pi05-cup-trial-w3y8jiun) | `pi05_lumo_flex/112088` / `Pick up the purple block.` | 30 s、未锁头/躯干 | **左臂成功抓起并抬离紫色积木**：第 1–4 块左臂直探紫色积木，第 6–7 块左夹爪实测闭合到 `84.6` 夹稳积木并抬高 `+5.7 cm`（见 `video-storyboard.jpg` `+12.83s`），橙色积木与水杯保持原位。 |
| [g4adw317](runs/pi05-cup-trial-g4adw317) | `pi05_lumo_flex/112088` / `put the purple block next to the cup.` | 30 s、热复用服务 | 16 块跑满，但 `next to` 偏离训练句式，左爪停在积木上方未闭合。 |
| [d_x8j0g_](runs/pi05-cup-trial-d_x8j0g_) | `pi05_lumo_flex/112088` / `put the purple block into the cup.` | 35 s、旧 `0.50 rad` 累计阈值 | 左臂成功抓起紫色积木并举到杯旁（`+13.70s`），第 8 块移向水杯时因平滑 25 步累计跨度 `0.552 rad` 触及旧 `0.50 rad` 阈值中止。随后将 `make_plan` 改为首步/相邻步跳变 `≤0.35 rad` + 整块累计跨度 `≤1.2 rad`。 |
| [2902k3h9](runs/pi05-cup-trial-2902k3h9) | `pi05_lumo_flex/112088` / `put the purple block into the cup.` | 35 s、修复 `make_plan` | 跑满 18 块：左臂抓起紫色积木（实测 `84.5`）抬高 `+14.2 cm` 移向水杯，但因头部漂仰 40°（`1.0 -> 0.313 rad`）、躯干扭转 22°（`-0.387 rad`），头相机丢失水杯视野，松爪将积木落在杯左约 3 cm 处（离机器人更远）。 |
| [647drdqd](runs/pi05-cup-trial-647drdqd) | `pi05_lumo_flex/112088` / `put the purple block into the cup.` | 35 s、锁底盘+锁躯干+锁头 | 头相机全程稳锁桌面与水杯，但因积木已被上一轮移至远处杯旁，锁死躯干导致第 8 块左肘完全伸直触及 `0.0 rad` 限位（`-0.09`）。随后改为默认**锁底盘 + 锁头部、允许躯干前倾**，限位软裁剪容差对齐 `cvap/s1_robot.py` 的 `0.15 rad`，并在正常结束时自动回初始位。 |
| [ak61owv3](runs/pi05-cup-trial-ak61owv3) | `pi05_lumo_flex/112088` / `put the purple block into the cup.` | 35 s、锁底盘+锁头、自动回初始位 | 跑满 18 块无报错，结束自动平滑回初始位并停机；因紫色积木紧贴远处水杯侧壁、接近臂展极限（`+30 cm`），左爪仅拨靠至杯沿未夹起，且躯干偏航仍带动头相机侧偏。 |

### 配套脚本新增能力与状态

- 默认权重切换为实机验证可稳定抓起的 `pi05_lumo_flex/112088`，默认指令切换为更易目视判定成败的 `"put the purple block into the cup."`（35 秒截止），默认开启启动复位 + 正常结束自动回初始位（`--return-to-init`）+ 锁底盘/锁头部。
- 新增 `bash run.sh reset`（平滑回 `pnp.parquet` 初始位）、`bash run.sh home`（回 SDK 默认 home）；升级 [stop.sh](stop.sh) 支持 `stop.sh`（安全停当前试跑并清残留子进程）、`stop.sh --reset`、`stop.sh --home`、`stop.sh --sdk-stop`（显式 SDK `stop_robot()`）与 `stop.sh --all`（连同常驻推理服务一并关闭）。
- 离线单测 `conda run -n jialong python -m pytest -v tests` **23 passed**；本轮收尾已执行 `bash stop.sh --all`，机器人已回到标准 `pnp.parquet` 初始姿态且常驻推理服务已停止。

### 2026-11-30 数值审计与起始位对齐后的成功放杯验证

针对“动作怪异 / 是否有数值计算 bug”完成全链路审计（250 Hz 指令间隔中位数 `4.00 ms`、单拍最大步长 `0.0021 rad`、`norm_stats.json` 正确匹配 `pi05_lumo_flex/112088`、`s1_action.py` 相对/绝对还原往返无误），排除数值计算 bug 后定位出核心原因：借用的 `pnp.parquet` 与 `pi05_lumo_flex` 训练分布显著错位（`head_pitch=1.000` 归一化 `+1.39` 越出 `q99=0.913` 并顶死 `0.89 rad` 硬件限位导致 `0.11 rad` 跟踪误差；躯干在 `±0.98/0.99` 边缘；右肩偏 `28°`）。

- 新增 [configs/init_pose_lumo_flex.json](configs/init_pose_lumo_flex.json)（取自同事 [suheng/pi05_s1_server/init.sh](file:///home/baifuhuang/suheng/pi05_s1_server/init.sh) 全部 15 轮实机使用的中位起始位）并设为默认起始位；同步将默认块间等待降为 `0.05 s`，并在每块首末步加入 smoothstep 速度平滑。
- 实机运行 `bash run.sh --execute --record-bag`，日志 [runs/pi05-cup-trial-ip7d0rbv](runs/pi05-cup-trial-ip7d0rbv)：
  - 跟踪误差从最大 `0.1101 rad` 降至 **中位数 `0.0245 rad`、最大 `0.0513 rad`**，无头限位顶死，共稳定完成 19 块（25 步、`speed=0.6`、`gripper_rate=200`、`rtc=off`）。
  - 左臂第 4–6 块先将紫色积木移至杯旁，第 11–13 块自主二次夹稳（实测 `84.4`）、抬高 `+13.9 cm` 移至黄色水杯正上方并松爪（`100 -> 0.5`），**成功将紫色积木放入黄色水杯中**；第 14–20 块收回手臂不再乱动，橙色方块与水杯保持原位（见 [video-storyboard.jpg](runs/pi05-cup-trial-ip7d0rbv/video-storyboard.jpg) `+19.97s` / `+24.98s` / `+29.98s` 与 [rollout-alignment.png](runs/pi05-cup-trial-ip7d0rbv/rollout-alignment.png)）。
  - 35.0 s 到点安全停机，自动平滑回到 `init_pose_lumo_flex.json` 起始位并关闭推理服务。最终成败标签仍由现场人员通过 `bash run.sh label runs/pi05-cup-trial-ip7d0rbv --success true ...` 登记。


### 2026-11-30 50 秒预算、实时训练数据采集、VLM/人工成败判定与真机动作回放

按现场需求补齐端到端真机采集、成败判定与回放验证闭环：

1. **默认回合时间延长至 50 秒**：[scripts/pi05_cup_session.py](scripts/pi05_cup_session.py) 默认 `DEFAULT_ROLLOUT_SECONDS = 50.0`、`DEFAULT_MAX_CHUNKS = 64`；50 秒内完成任务记为成功，否则记为失败。
2. **实时 30 Hz LeRobot v2.1 训练数据采集**：新增 [scripts/rollout_dataset.py](scripts/rollout_dataset.py)（`RolloutDatasetCapture`），在 250 Hz 控制线程外以 30 Hz 同步采集三路相机原始 JPEG、25 维实测关节状态 `joints_dict.joints_position_state` 与实时下发命令 `joints_dict.joints_position_command`，回合结束后原子写入 `/home/baifuhuang/jialong/collected_episodes`：
   - `data/chunk-000/episode_NNNNNN.parquet`
   - `videos/chunk-000/{images_dict.head.rgb,images_dict.left.rgb,images_dict.right.rgb}/episode_NNNNNN.mp4`（H.264 `yuv420p` 30fps）
   - `meta/{info.json,tasks.jsonl,episodes.jsonl,episodes_stats.jsonl,episode_records.jsonl}`
   - `snapshots/episode_NNNNNN_{init_head,final_head,final_triptych}.jpg`
   - `s1_manifest.json`（仅纳入 `final_verdict=true`、无接管、长度 `>=32` 的 RFT 合格回合）与 `s1_manifest_all.json`（全量回合，可直接供同事 `suheng/pi05_s1_server/s1_pi05.py` 的 `S1Mixture` 读取）。
3. **VLM 自主判定 + 人工覆盖判定**：新增 [scripts/episode_judge.py](scripts/episode_judge.py)，回合结束停机后（回初始位前）读取 `final_head.jpg`（及 `init_head.jpg`），支持 OpenAI 兼容 VLM（`--vlm-url` / `VLM_API_URL`）、Anthropic Vision API（`ANTHROPIC_BASE_URL`），并在 VLM 接口不可用时自动回退至分辨率归一化的本地桌面视觉判定器（`hsv_cup_fallback`，已在历史实机帧 `ip7d0rbv`→`True` 与 `rwxrpte1`→`False` 上验证通过）。支持通过 `bash run.sh judge <target>` 重跑判定，以及通过 `bash run.sh label <run_dir|episode_idx> --success true|false|uncertain` 人工覆盖并自动重建 `s1_manifest.json`。
4. **已保存动作数据读取与真机回放**：在 [scripts/s1_rollout_runtime.py](scripts/s1_rollout_runtime.py) 新增 `run_episode_replay`、在 [scripts/pi05_cup_robot.py](scripts/pi05_cup_robot.py) 与 [scripts/pi05_cup_session.py](scripts/pi05_cup_session.py) 新增 `bash run.sh replay <source> --dry-run|--execute`，自动校验 Parquet + 3 路视频帧数、平滑移动至第 0 帧（底盘保持原位）、250 Hz 按保存的 `joints_dict.joints_position_command` 回放整条轨迹、生成 `replay_report.json` 与 `replay_comparison.png`，结束后自动回到 `init_pose_lumo_flex.json` 并停机。

#### 实际执行的验证记录

- **双环境编译与离线单测**：`/usr/bin/python3`（3.8.10）与 `.venv/bin/python`（3.11.13）`py_compile` 全部通过；新增 [tests/test_dataset_judge_replay.py](tests/test_dataset_judge_replay.py) 在 `.venv/bin/python` 与 `/usr/bin/python3` 下均 **4/4 passed**，`conda run -n jialong python -m pytest -v tests` **26 passed, 1 skipped**（跳过项为缺少 pyarrow 的 conda 环境，已在前两个环境实测通过）。
- **真机 50 秒采集与自动判定试跑（[runs/pi05-cup-trial-2h4281lg](runs/pi05-cup-trial-2h4281lg)）**：
  - `bash run.sh --execute --record-bag`：执行 29 块、12,491 条 SDK 指令、精确 50.0 s 线程截止；实时导出 [episode_000000.parquet](collected_episodes/data/chunk-000/episode_000000.parquet)（**1503 帧 @ 30.0 Hz、50.10 s**）与 3 路 1503 帧 H.264 MP4；`max_dt_error_s = 3.3e-6 s`，`delta_roundtrip_error = 0.0`。
  - **训练加载器直读验证**：同事 `s1_pi05.S1Mixture(s1_manifest_all.json, horizon=32)` 直接读取 `episode_000000`，返回 `len=1472`、`state=(25,)`、`actions=(32, 25)` 及 3 路解码张量。
  - **成败判定验证**：本机 `ANTHROPIC_BASE_URL` 代理返回 HTTP 503，自动回退 `hsv_cup_fallback` 判定 **失败**（`confidence=0.85`）；目视核对 [final_triptych.jpg](runs/pi05-cup-trial-2h4281lg/final_triptych.jpg) 确认紫色积木留在桌面杯旁、未入杯，判定准确。随后用 `bash run.sh label 0 --success false ...` 验证人工标注同步写入 `episode_records.jsonl`、`s1_manifest.json`（`eligible_episode_indices=[]`）与 `session_result.json`。
- **真机读取与全轨迹动作回放验证（[runs/pi05-replay-j45_vso2](runs/pi05-replay-j45_vso2)）**：
  - `bash run.sh replay 0 --dry-run`（[runs/pi05-replay-n7_ayev9](runs/pi05-replay-n7_ayev9)）校验通过；
  - `bash run.sh replay 0 --execute --speed 1.0` 读取 `episode_000000.parquet` 全部 1503 帧（51 chunks、12,569 条 SDK 指令）并在 S1 真机完整回放，实测追踪误差 **中位数 `0.0266 rad`、最大 `0.0379 rad`、最大夹爪误差 `0.72 / 100`**，生成 [replay_comparison.png](runs/pi05-replay-j45_vso2/replay_comparison.png) 与 [replay_report.json](runs/pi05-replay-j45_vso2/replay_report.json)；回放终帧与原采集终帧三相机画面一致，结束后自动平滑回到 `init_pose_lumo_flex.json` 并执行 `bash stop.sh --all` 确认无残留进程。

- **锁腰版 50 秒实机试跑（[runs/pi05-cup-trial-ha971n5d](runs/pi05-cup-trial-ha971n5d)）**：
  - 将 `lock_torso` 默认设为 `True`（`locks=chassis:1,torso:1,head:1`）后实机执行 `bash run.sh --execute --record-bag`：执行 29 块、12,493 条 SDK 指令、精确 50.0 s 截止；腰部与头部全程稳锁（复位差 `torso_rad=0.009 rad`、`head_rad=0.031 rad`），头相机始终正对桌面与水杯。
  - 实时导出 [episode_000001.parquet](collected_episodes/data/chunk-000/episode_000001.parquet)（1503 帧 @ 30.0 Hz、3 路 1503 帧 H.264 MP4，`verify_episode_dataset` 通过），自动判定 **失败**（`hsv_cup_fallback`，桌面杯外紫色像素 `259px -> 255px`），与 [final_triptych.jpg](runs/pi05-cup-trial-ha971n5d/final_triptych.jpg) 一致。
  - 对比 [ha971n5d/rollout-alignment.png](runs/pi05-cup-trial-ha971n5d/rollout-alignment.png) 与成功回合 [ip7d0rbv/video-storyboard.jpg](runs/pi05-cup-trial-ip7d0rbv/video-storyboard.jpg) 发现：`pi05_lumo_flex/112088` 原训练数据包含“腰部微转/前倾 + 左臂协同”的耦合动作；完全锁死躯干 4 自由度后，模型仍按“腰已向右转”的假设输出左臂相对关节角，导致左爪偏到紫色积木左侧空桌面（`Left TCP Y = +18 cm`）、左腕相机全程未看到紫色积木。

- **腰部限幅试验与恢复默认完全锁腰（[runs/pi05-cup-trial-jf7h74_p](runs/pi05-cup-trial-jf7h74_p)）**：
  - 试验腰部限幅（`pitch ±0.28 rad`, `yaw ±0.55 rad`）：50.0 s 完成后导出 `episode_000002` 并自动判 **失败**；回合结束自动回初始位时 SDK 触发告警 `(13000000, 13136012)` 并因跟踪误差 `0.879 rad` 安全停机。
  - 按现场要求将默认配置恢复为**完全锁定底盘 + 腰部（躯干）+ 头部**（`--lock-torso` 为默认，保留 `--clamp-torso` / `--unlock-torso` 为显式可选项），并通过 `py_compile` 与 `pytest`（26 passed, 1 skipped）及 `stop.sh --all` 清理验证。

### 2026-11-30 新增 VR 遥操 30 Hz LeRobot 同步录制与 `control_mode_labels` 字段

- 在 [scripts/rollout_dataset.py](scripts/rollout_dataset.py) 新增 `control_mode_labels` 列（`0` = policy rollout，`1` = human intervention / teleop），同步写入 Parquet、`meta/info.json` 与 `meta/episodes_stats.jsonl`。
- 在 [scripts/s1_rollout_runtime.py](scripts/s1_rollout_runtime.py) 的 `RosStreams` 增加可选 `subscribe_commands=True`（纯只读订阅 `/<part>/joint_space_command`，缺失或未发布部件按部件回退实测 `joint_space_states`，不初始化 SDK、不抢占 `/astribot/control_rights`）。
- 在 [scripts/pi05_cup_robot.py](scripts/pi05_cup_robot.py) 与 [scripts/pi05_cup_session.py](scripts/pi05_cup_session.py) 新增 `bash run.sh record-teleop`（默认保存到 `/home/baifuhuang/jialong/teleop_episodes`，支持交互式回车开始/停止并逐条打标，也支持 `--duration` 定时录制和 `--vr-trigger`）。
- 已通过真机 ROS 流 2 秒只读实测验证：输出 63 帧 @ 30 Hz、`control_mode_labels` 全为 `1`、`verify_episode_dataset` 与同事 `s1_pi05.S1Mixture(s1_manifest.json, horizon=32)` 直接读取通过、`replay --dry-run` 通过。

### 2026-11-30 将真机运行时与采数/判定/回放体系适配至 `/home/baifuhuang/jialong_vqvla`

- 升级 [scripts/rollout_dataset.py](scripts/rollout_dataset.py) 与 [scripts/s1_rollout_runtime.py](scripts/s1_rollout_runtime.py)：支持 `cartesian29` 模式下的 30 Hz LeRobot + `cartesian29_state`/`cartesian29_command` + `control_mode_labels` 双空间落盘、修复 `reset_to_start_pose` 在 `cartesian29` 下的 25 维关节读取、新增 `lock_right_arm` / `cartesian_rate=0.25` / `send_only_head_image` / `infer_image_max_width` / `sync_max_age` / `extra_infer_payload` / `reset_on_first_chunk`。
- 升级 [/home/baifuhuang/jialong_vqvla/run_vqvla.sh](file:///home/baifuhuang/jialong_vqvla/run_vqvla.sh)、[vqvla_client.py](file:///home/baifuhuang/jialong_vqvla/vqvla_client.py) 与 [stop_vqvla.sh](file:///home/baifuhuang/jialong_vqvla/stop_vqvla.sh)，实测通过：
  - 云端 `http://127.0.0.1:18080/health`（`arm_B_delta_aug_gripstate/step-448`，`absolute_cartesian29`，`s5t`）与本机 S1 实时 `cartesian29` ROS 流（`receipt_skew=8.5 ms`）连通；
  - `bash run_vqvla.sh dry-run --prompt "put the purple mug in round woven basket" --execute-steps 2 --collect` 实测通过（`shape=[32, 29]`，`infer=197.5 ms`，64 帧 @ 30 Hz Parquet 含 `joints_dict.*` + `cartesian29_*` + `control_mode_labels` + 3 路 H.264 MP4），`replay 0 --dry-run`、`label 0 --success true`、`pytest`（26 passed, 1 skipped）与 `/usr/bin/python3` 单测（4/4 passed）全部通过。
