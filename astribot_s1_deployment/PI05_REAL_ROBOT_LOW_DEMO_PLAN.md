# π0.5 少示范适配与自主成功轨迹后训练方案

2026-11-29，v0.3 单任务真机草案。首轮建议用现有积木和杯子，先确认 5 条人工示范能生成少示范底座 B，再固定尝试 10 次来检查能否获得可训练的自主成功经验。限时、手臂、场景和训练预算待现场冻结。C0 已在本机离线推理一帧历史真机观测。复现命令和实测数据见 [DEVELOPMENT.md](DEVELOPMENT.md#2026-11-29-π05-真机资产复核与离线回放)。

## 1. 研究问题与适用范围

固定同一个 π0.5 初始 checkpoint C0 和 5 条新增人工示范，比较加入自主成功轨迹的监督后训练 R，与相同训练预算的继续纯示范 SFT E，在独立预留场景上的闭环成功率。B 为少示范 SFT 后冻结的共同起点。主比较为 R−E，辅助比较为 R−B 和 E−B。

VQ-VLA/LIBERO 的成功筛选 RFT 结果只提供实验动机。候选排序、DPO 和条件 token 的既有结果也只用于约束本轮设计。本轮训练目标采用本地连续动作 flow-matching 监督损失，自主成功 episode 提供额外监督样本。奖励模型、世界模型、GRPO、多样本动作平均均列为后续独立研究变量。

**建议将本地 `pi05_lumo_50k/50000` 作为 C0。** 已验证其 metadata 为 `pi05_s1_joint25`、global_step 50000、π0.5、action_dim 32、horizon 32。它已在 S1 数据上适配。本研究因而回答“机器人已适配模型上的少量新增示范适配”问题。新增任务在 C0 原始训练中的出现情况待确认，原始 manifest 当前不可得。

| 资产 | 已验证事实 | 实验含义 |
| --- | --- | --- |
| C0 | `/home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_50k/50000`，权重 7,473,091,464 bytes | 建议固定起点 |
| C0 文件身份 | 权重完整 SHA256 `1687c889d98c7318ca871c7f126011e0fbb6f55241882cc501468b9430337a6a` | 后续 B/E/R 记录父权重身份 |
| C0 归一化 | `assets/local_s1_joint25/norm_stats.json`，state/actions 的 mean/std/q01/q99 均 32 维 | 继承并冻结，三组使用相同文件 |
| 归一化文件身份 | SHA256 `2eb4eed36ec4e9d974c888415b46e7504d92d85041804a5662578edbf085fc0d`，与部署根目录训练 assets 文件相同 | 冻结统计量，免于新增数据划分泄漏 |
| 另一适配权重 | `ckpts/pi05_lumo_flex/112088`，metadata 为 `pi05_flex_joint25`，统计量 SHA 与 C0 不同 | 单独保留身份，实验登记后固定一个 C0 |
| NAS 的 base 命名权重 | 两处 `pi05_base_bfloat16` 有双分片文件与索引，config 为 `Pi05Model` | base 身份来自本地命名和 config，来源、官方校验值及 OpenPI 转换兼容性待确认 |
| 成功执行证据 | 存在命令发送、反馈与 chunk 完成日志 | 所选权重的完整任务成功、无接管与录像证据链待建立 |

NAS 权重及花卉、爆米花、茶包等其它权重详见证据文档。当前单文件 OpenPI loader 与 HF 双分片权重具有不同装载接口。C0 选择依据是已有 joint25 合约和本机部署链路，语义成功证据仍需在后续接口试次中补齐。

若 C0 原始来源暂无法追回，在协议中保留 unknown 并报告其先验暴露限制。本轮新增训练/开发/测试仍按预先登记的场景和 episode 隔离，关于任务新颖性与 C0 从未见过相应场景的主张需要额外来源证据。

## 2. 现场条件与推荐任务

现场是 Astribot S1 双臂，模型使用头与双腕三路 RGB 和 joint25。现场物料为两块积木和一个水杯。

**建议任务为将指定积木放进直立的空杯，第二块积木留在桌面。** 先手动比对杯口内径、积木截面和松爪所需间隙，并确认杯子可稳定、重复复位。示范前用实际颜色或起始位置确定目标，在每个场景用同一句指令。若杯口间隙或稳定性不够，选定备选任务“将指定积木放在杯旁的标记区”，使用同一套限时与人工判定流程。

- 入杯成功要求指定积木完全进入杯内、夹爪松开且与积木脱离、杯子直立、第二块积木留在原位附近，并保持至截止，建议至少连续 2 秒。备选任务把“完全进入杯内”替换为“整个积木投影落在标记区”。
- 建议用现场操作者熟悉的单臂示范，另一臂和底盘采用固定复位姿态，仍记录全量 joint25。工作区、手臂、起始姿态及复位方式在采示范前登记。
- 5 条示范覆盖预先设置的几种可复位摆放。分别登记训练、接口开发及独立测试场景，保存杯和两块积木的位置、朝向及复位后照片，试次结束后在现场人员复核时保留截止画面及其前后录像。
- 人工示范复用现有 VR/采集流程。采集入口为 [save_data_server_abs.py](/home/baifuhuang/Music/vr_save_data_server/scripts/save_data_server_abs.py)，现场需确认该实例的遥操作、急停、控制权交接和复位方式。运行中的人工纠正、手动物体移动或遥操作切换记为接管。

## 3. 数据预算、隔离与时间顺序

1. 先以独立工程试次验收观测、动作、计时、记录、接管与落盘。每次用唯一 episode ID。
2. 用当前遥操作流程试录一条并验证 raw 可完整读取、三相机和命令来源可追踪。通过接口核验后，按预先编号的 5 条有效完整人工示范从 C0 做 SFT，得到 B，登记权重、统计量和训练来源。若现场另外采 5 条，先隔离供第 9 节使用。
3. 用 B 按预先登记的训练场景、复位表和 seed 表固定尝试 10 次，保留全部尝试。先报告“人工判定的无接管自主成功 / 10”和“其中可构造合法 32 步训练窗口的 episode 数”。如果采集前已冻结数据规则，可将这批合格轨迹用于首轮 RFT。接口开发和独立评测另计。
4. 从同一 B 分别继续训练 E 和 R，冻结最终 checkpoint。零可用正例时记录首次失败阶段、排除原因及数量，Stage 1 RFT 此时缺少自主监督数据。
5. 若要评估增益，在训练采集之外用预留场景交错测试 B/E/R。完整 pilot 的建议预算见第 7 节。原先的两任务 100 次采集、180 次评测仅作为后续扩展估算。

固定训练示范和合格自主成功 episode 通过白名单导出。接口开发、预留示范与测试 episode 及其转码、裁剪版本均与训练隔离。建议继承 C0 的归一化统计量，并固定为 B/E/R 共同文件。C0 原始数据的划分与任务来源还有待追回。

## 4. B/E/R 三组实验

下表的训练超参数均为建议值。外部训练 GPU 尚待落实。正式运行前使用独立工程数据验证内存、数值与装载接口，随后冻结预算。

| 项目 | B | E | R |
| --- | --- | --- | --- |
| 初始化权重 | 固定 C0 | 固定 B | 同一固定 B |
| 数据 | 固定 5 demo | 相同固定 5 demo | 相同固定 5 demo + 合格自主成功 episode |
| 训练更新 | 1,000 次 | 再训练 500 次 | 再训练 500 次 |
| 有效 batch | 4 个 32-step chunk | 4 | 4 |
| 建议 batch 来源构成 | 4 demo chunk | 4 demo chunk | 2 demo chunk + 2 自主成功 chunk |
| 可训练参数 | 全参数，保存名称与数量 | 与 B 相同 | 与 E 相同 |
| 优化器 | 新建 AdamW | 从 B 权重新建 AdamW | 从同一 B 权重新建相同 AdamW |
| 学习率与精度 | warmup 100 后恒定 1e-5，BF16 | warmup 50 后恒定 1e-5，BF16 | 与 E 相同 |
| 其它优化器值 | β=(0.9,0.95)，eps=1e-8，weight_decay=1e-10，grad clip=1.0 | 相同 | 相同 |
| checkpoint 规则 | 恰好第 1,000 个成功 optimizer update | 恰好第 500 个继续 update | 同左 |

E/R 的继续训练采用相同 B 权重并共同重置优化器状态，放弃 C0 与 B 的历史动量。这是本草案的实现选择，记录于训练元数据。两组以相同训练 seed 42 起步，数据顺序及 flow noise 的随机流单独记录。主结果针对本轮训练 seed 与本轮采集集。

采样按来源配额组 batch。每个来源内先等权抽 episode，再在该 episode 内均匀抽合法 anchor，允许有放回重复。记录 episode 抽样次数。正例只有 1–4 条时报告有多少条有效 episode 及实际重复率。R 与 E 的配置共同被冻结以后再开始独立评测。

E/R 必须匹配实际成功 optimizer update 数、有效 batch、precision、参数名与数量、优化器、梯度裁剪、scheduler、数据增强和停止规则。三组均关闭 EMA，使用相同的现有训练图像增强并登记实现。NaN 跳步、恢复及数据读取错误单独计数。训练中断后从最近完整 checkpoint 恢复，保留 RNG、采样器及 optimizer 状态，禁止将恢复步骤重复计入更新预算。若需要梯度累积以适配设备，应先在共同接口中实现并冻结两组相同的 microbatch 与累积数。

采用最终预算点 checkpoint。中间 checkpoint 可用于恢复与数值排障。开发或测试成功率均不参与 checkpoint 选择。现有 trainer 的保存条件存在最终步数边界细节，需核对 metadata 与实际 optimizer 计数，使 B=1000、E/R=500 的导出规则可核验。

### 固定推理设置

建议统一使用单次连续 flow 采样、Euler 10 steps、horizon 32、joint25 输出、每次执行前缀 8 个预测目标、模型名义 fps 30、SDK command loop 250 Hz、speed 0.25、`state-type=current`、RTC 关闭。图像使用同一三路 RGB、224×224 letterbox 和同一 prompt。语言内容在各组中逐字相同。上述前缀、speed 和频率是工程起点，实际持续时间须经接口计时验证后冻结。

### 回合时限与人工判定

建议先按 60 秒设计，现场用独立工程试次计时后冻结。模型预先 ready、操作者完成复位后，按下开始时记录 `started_monotonic_ns` 与 `deadline_monotonic_ns`，涵盖首帧观测、HTTP 推理、执行、重规划和保持。限时模式按经过时间结束，`--max-chunks` 的原有次数上限不参与正常结束判定。接管、急停或运行异常可提前结束。

1. 截止检查进入 SDK 下发循环，与观测及 HTTP 等待独立。截止时停止接收新计划、阻止继续下发，触发 SDK `stop_robot()`。迟到的推理返回只供诊断。记录最后下发、停止请求、返回状态及测得运动停止时间（有反馈时）。工程验收应覆盖推理请求仍阻塞、正在插值、保持中和接管时的行为。
2. 到点落盘截止前的轨迹，结束原因写 `termination_reason=deadline`。保留完整录像、状态、命令和接管事件，复位动作单独记录。由现场人员随后根据截止前录像写入 `semantic_success=true/false/unknown`、标注人、证据时间段和接管情况。到点停止可以对应人工成功或失败。判定前标签为 unknown。
3. 使用独立标签 sidecar 关联已 finalize 的 raw 与 episode ID。首轮 RFT 只读取人工确认成功、全程无接管、完整且通过对齐审计的 episode。排除截止后、接管后、复位和未执行的预测动作。

当前部署入口的 15 秒 HTTP、观测等待与 `--max-chunks` 均是局部上限。命令层整回合截止、录制关联和人工标签闭环仍待接入。

预先生成测试 seed。相同任务/场景/时间块的三组使用同一个推理 seed，组别顺序使用另一个固定随机流产生。当前 loop 每个 chunk 重传同一 attempt seed，server 据此重新生成噪声，这一行为也随推理代码固定。训练采集与测试使用不同 seed 清单。记录实际命令次数、推理次数、时延和 episode 时长，便于解释时间限制下的成功率。

## 5. 连续动作训练与执行数据合约

### 已确认的本地接口

`s1_action.py` 定义 25 维顺序如下，索引采用 Python 的左闭右开规则。

| 切片 | 部件 | 代码/部署文档中的单位 |
| --- | --- | --- |
| 0:3 | chassis x,y,yaw | m,m,rad，具体参考坐标系待现场确认 |
| 3:7 | torso | rad |
| 7:14 | left arm | rad |
| 14 | left gripper | SDK 0–100 |
| 15:22 | right arm | rad |
| 22 | right gripper | SDK 0–100 |
| 23:25 | head | rad |

训练时每个未来动作的非夹爪坐标减去该 chunk 同一个起点观测 state，夹爪保持绝对值。推理执行前还原为绝对 joint25。state 和动作经 q01/q99 quantile normalization，模型输入输出 pad 到 32 维。不得将该差分解释为相邻动作之间的增量。关节名称、正方向、底盘 frame、夹爪开闭方向、零点和有限值范围需通过原始记录与 SDK 合约核对。

模型 forward 为连续动作 flow matching，构造 `x_t=t*noise+(1-t)*actions`，监督 `noise-actions`，返回逐元素 MSE。现有 `S1Mixture` 只抽 episode 内完整 32-frame 窗口，anchor 数为 `max(0,L-31)`，尾部 31 个起点被排除。当前 trainer 直接 `losses.mean()`，缺少显式动作维度 mask。实施时建议共同为 B/E/R 增加 `action_valid_mask`，真实 25 维为 1，pad 7 维为 0，采用 `sum(mask*loss)/sum(mask)`。mask 需贯通 S1Inputs、后续变换、collate/Observation 和 trainer，目前输入变换只保留既定字段。保留完整窗口策略，时间 mask 在合法窗口内全为 1，跨边界、缺帧和未执行位置为 0 并排除对应窗口。短于 32 帧的完整 episode 仍保留在尝试与成功统计中，其训练可用窗口数为 0。

### 必须完成的时间与来源核查

1. 每路相机、每部件测得 state、控制 command 分别保存源时间戳、本机 monotonic receipt 与 wall time。注明各自 clock_id，检查时钟偏移、漂移、乱序、丢帧及最大延迟。当前观测桥使用接收时间控制新鲜度，代码中的 1 秒 age 与 0.25 秒 skew 属于部署容差。训练对齐需另测源时钟和实际同步误差。
2. 原始 state 必须为测得关节状态。保存 desired state 作为诊断字段。SDK 成功返回的 command、反馈状态和跟踪误差分别保留，SDK 内部或驱动异常用状态字段表示。`sdk_commands.jsonl` 记录的是 SDK 调用后目标，低层实际接收及物理实现情况需与驱动命令 topic、反馈一并核对。
3. 当前 speed=0.25 时单目标基础时长至少 `1/(30*0.25)=0.1333s`，8 个目标至少 1.0667s，速度限制可能继续延长，之后还含 0.3s settle 与观测/HTTP 间隙。250 Hz 插值、保持命令和下一次 replanning 均属于实际执行流。前缀 8 与完整预测 32 的差异必须进入日志。
4. 建议训练数据采用**真实经过时间的 30 Hz 统一时间轴**，保存原始采样频率与重采样映射。每帧观测以头相机源时间为锚，经时钟映射匹配测得 state 和双腕图像，记录偏差。动作标签为该时刻最近已经下发且有效的命令，用前值保持构建实际命令序列。观测采用因果可用数据，超过预先冻结的容差即将窗口标为无效。建议先评估图像 33ms、状态/命令 20ms 的容差能否实现，再冻结实际值。
5. 每个训练 anchor 的 32 步标签可跨同一 episode 内多次 replanning，但全部必须来自后续真实执行命令。连续录制覆盖推理间隙与保持阶段。预测中未执行的后 24 步只作为诊断字段保存。终止之后的动作和复位命令从训练窗口排除。
6. 真实时间重采样会体现 speed 和 velocity limiting 后的行为。应量化 demo 与 autonomous 数据的速度、保持占比、动作分布及重采样误差，检查是否产生重复降速或较多超时，并在工程阶段决定共同执行设置。禁止通过虚构执行后缀或压缩时间轴补足 horizon。若对齐审计未通过，该批数据只进入资产与尝试统计，修复接口后重新制定有上限的采集批次。
7. 当前 translator 对 state/command 各自使用 nearest timestamp。部分锁定部件缺 command 时会填入 state。缺失 `episode_success` 默认 1，缺失 `control_mode` 默认空列表。新实验的训练导出器需读取 raw 字段存在性、finalize 信息与实际 command 来源，将填充值显式标为推导来源并从真实 command 监督中排除。锁定部件应实际记录持续保持命令，或由共同的有效维度 mask 排除。

建议离线验收至少覆盖两个完整 episode、一次人为模拟的中断文件、一个末尾窗口及一次未执行后缀。逐帧可视化三相机、测得 state、下发 command、动作还原和时间差。核对归一化往返、全 25 维单位和名称、合法窗口计数及 mask。模型加载的 missing/unexpected keys 必须核清并记录。工程检查使用独立数据，测试数据保持隔离。

## 6. 数据字段与标签

延续现有 HDF5 名称。raw 顶层 attrs 保留 `control_mode` 与 `episode_success`，standard HDF5 保留 `control_mode_labels` 和 `episode_success` attr。新增字段建议写入 sidecar，转换时保留来源映射。

| 层级 | 必须保存的内容 |
| --- | --- |
| 实验身份 | experiment/protocol version、task_id、scene_id、split、attempt_id、episode_id、组别盲码、operator、开始结束时刻 |
| 模型与软件 | checkpoint 完整 hash、父 checkpoint hash、代码 SHA/commit、stats hash、prompt、train/infer seed、sampler steps、chunk horizon、execute_steps、speed、各频率 |
| 原始观测 | 三路完整原始录像或可无损恢复的原始 JPEG 帧流、原始 timestamp/clock_id/receipt、frame_id、解码/缺帧标志、每部件 measured joint position/velocity、desired state |
| 动作 | 完整 prediction 与 prediction_id、选取前缀范围、执行计划、插值后实际下发 command、SDK/驱动返回状态、command timestamp、与 prediction/anchor 的关联、限幅/时间拉伸、measured feedback |
| 控制事件 | 起始控制模式、所有模式切换、切换请求与生效时刻、控制权变化、接管/物理移动/急停事件与原因、事件来源是否缺失 |
| 结果 | outcome、semantic_success、无接管判定、结束原因、time_limit、标注人和复核人、证据视频时间段、标签置信/争议、采集与文件错误 |
| 复位 | 目标模板、实际积木/杯姿态与偏差、机器人起始 measured joints、开始照片、复位耗时、操作者 |
| 训练导出 | source_episode、原始文件 hash、归一化前 state/action、原始到重采样索引、时间偏差、命令来源、action_valid_mask、episode 边界、合法 anchor 数、采样权重 |

独立记录结束原因 `termination_reason`、现场人员填写的 `semantic_success` 和接管事件。汇总 `outcome` 时优先计接管，其后计运行错误和不确定，其余按人工判定计成功或失败。人工判失败且到点的次数可单列为超时失败。成功完成后到点也保留相同的 `deadline` 终止原因。

首轮 R 的准入要求为完整 episode，`outcome=success`，原始录像可核验，全程无接管、无人工物体辅助、干预记录来源完整且结果标签确定，时间/动作对齐审计合格，并至少有一个合法训练窗口。`control_mode_labels` 全零还需要源字段、起始控制模式和事件通道完整性支持。接管轨迹单列保存。失败、超时、运行错误与不确定轨迹全部保留供统计和诊断，后续模仿实验需单独登记其用途。失败 episode 的标签仅描述本次整体结果。

采集程序保持 `.hdf5.tmp_recording` 到确认 finalize，再原子命名为正式文件。接收丢包、记录队列满、录像中断等均记录为数据质量事件。禁止运行 `abnormal_delete` 等删除结果的指令清理本实验失败样本，所有删除请求只记为事件并将文件保留到实验归档。

## 7. Pilot 评测与统计

### 试次安排

首批 10 次用于检查可采性。独立评测若开展，建议每组 30 个完整尝试槽位，共 90 次。选 10 个预留场景，各在 3 个时间批次重复。每个“场景、时间批次”形成含 B/E/R 各一次的区块，共 30 个三试次区块。预先随机化区块顺序及区块内组别顺序，并使六种排列尽量均衡。每个时间批次覆盖三组，避免某组集中在单一时段。

同一场景的三次时间重复计入同一场景簇。报告当前任务的 10 个场景条件与每组 30 次尝试，以及每次复位偏差。测试场景和成功判据在 B/E/R 测试前冻结，评测操作者使用固定复位模板，标注人尽可能只看到盲码录像。

本机 GPU 容量对应单模型部署，现有服务固定一个 checkpoint。交错评测需在停止上一尝试后按组加载，并检查 health 与 hash。30 个三试次区块内有 60 次组间切换，跨区块还会产生切换，整个 90 次顺序最多 89 次相邻切换。载入、预热与清空旧策略状态使用同一流程，单独计时，模型准备完成后再开始试次计时。

### 指标和异常处理

- 主指标为每个预定槽位的无接管完整成功指示，满足标准记 1，其余主类别记 0。组内分母预定为 30。同时报告已启动、已完成、有完整录像及各异常类别数量。
- 主要效应为 `Δ_RE = p_R - p_E`。辅助效应为 R−B 与 E−B。另报告成功耗时、干预率、超时率、运行错误率与复位偏差，解释实际闭环行为。
- 每个槽位分配唯一 ID。启动后发生软件、SDK、记录或网络错误计 runtime_error。标签无法确认计 uncertain。计划内缺失或未启动槽位明确记 missing，并在主分母中记 0。保留所有原始结果、停止原因和实际完成数量。
- 运行错误、uncertain、missing 均单列。对 uncertain/missing 另给最坏与最好成功界限，同时给 R−E 对应界限。运行错误按执行结局保留为主指标 0。若需要恢复后追加尝试，使用新 ID、追加预算和单独结果表，原试次继续保留。
- 所有指标、分母和场景簇在开测前登记。测试标签、录像、观测、归一化统计和场景成功率只用于最终分析。

### 95% 区间

建议采用按场景的 cluster bootstrap，重复 10,000 次。每次有放回重采样 10 个 scene_id，整体携带该场景的 3 个时间批次及每批 B/E/R 三元组，计算各组成功率及组间差。报告 2.5% 和 97.5% 分位数及 bootstrap seed。这样保留实际的场景重复与时间区块结构。

Pilot 只有 10 个场景簇，区间稳定性有限，需同时呈现场景级差值、各时间批次结果与完整计数。可用每场景跨三个时间批次的 R−E 平均差做基于场景的 t 区间敏感性分析。区间条件于本轮三个时间批次，共同时段漂移通过批次结果呈现。全成功、全失败或全部场景差值相同时，经验 bootstrap 可能退化，需显式标注，正式样本量规划采用二项/分层模拟处理边界不确定性。真实初态与复位存在偏差，统计结论针对此处实际区块设计。

### 继续、修复与停止规则

建议将有实际意义的提升阈值预定为 +10 个百分点。Pilot 点估计达到该阈值、R 的监督来源可核验且数据/执行异常未主导结果时，进入正式实验规划。95% 区间跨 0 时表述为待复验信号。若非退化区间下界大于 0，可记录为本轮固定模型与场景范围的证据，仍需多 seed 正式实验确认稳定性。

零正例、正例只有 1–4 条、明显地板/天花板效应或区间过宽时，完整报告结果与局限，评估新的预算方案。Δ 的 95% 上界低于 +10pp 时，优先停止当前增益假设的扩展，检查下一轮是否需要变更任务或预算。R 明显退化时检查执行时序、归一化、来源权重及成功标签，工程修复形成新协议版本。

建议出现需现场规程处理的安全事件时立即结束该尝试。累计已启动至少 20 次后运行错误占比超过 10%，或首批 10 次训练采集中的接管达到 2 次时，暂停该协议版本进行接口检查，保留所有已产生结果和未完成清单。参数、控制或数据合约改变后，后续数据按新版本报告，旧版本结果继续保留。上述阈值属于建议的工程判断规则，需在实验登记时冻结。

### 正式样本量

以双侧 α=0.05、power=0.8 的独立二项比例近似作参考，E=0.50、R=0.65 约需每组 170 次，E=0.50、R=0.60 约需 388 次，均未计场景相关、训练随机性及多重比较。参考公式为 `(z_.975*sqrt(2*pbar*(1-pbar)) + z_.8*sqrt(pE*(1-pE)+pR*(1-pR)))² / Δ²`，向上取整。

正式设计应利用 pilot 的场景差异、时间漂移、组间相关与异常率，模拟预定的场景/时间区块设计并以R−E计算 power。优先增加独立场景条件。每场景重复 m 次时，`1+(m-1)*ICC` 可作忽略组间相关的设计效应敏感性参考，最终采用区块模拟确定样本量。正式协议使用新预留场景，pilot 场景退出正式测试池。建议至少 3 个、资源允许时 5 个独立训练/采集 seed，按 seed 重复 B 训练与各自预先固定预算的采集，再做分层分析。相应示范、采集和训练预算需重算。

## 8. 资源与人工预算

| 项目 | 已测/已知条件 | 本轮建议预算或待测内容 |
| --- | --- | --- |
| 推理 GPU | RTX 4070 SUPER，12,282 MiB，调研快照已用约 836 MiB | 实际单帧推理的峰值与延迟见开发记录 |
| CPU/RAM | i5-14600K，20 logical CPU，31 GiB RAM，可用约 19 GiB，swap 975 MiB 已用约 916 MiB | 视频录制和转换峰值需计时测内存 |
| 本地磁盘 | root 915G，可用 116G，已用 87% | 训练产物与原始视频需规划分层落盘 |
| NAS | CIFS `/mnt/nfs_share`，快照可读，容量 943T、可用 178T | 实际配额、带宽、写权限及断连恢复待确认 |
| 训练 GPU | 本机仅见 12GB 卡 | 建议预留单张 80GB 级设备并实测 batch=4，全参数能否容纳待验证 |
| 软件文档资源参考 | bundled OpenPI README 给出推理 >8GB、LoRA >22.5GB、full >70GB | 文档估计仅用于申请资源 |
| 网络 | 两个有线接口 up，NAS 与 ROS master 元数据读取成功 | 公网及外部训练机连通性待核实，使用现有本地 tokenizer/权重准备离线包 |
| 人力 | 现有人力排班待确认 | 建议 1 名熟悉急停/接管的操作员 + 1 名复位与标注人员，争议标签第二人复核 |

首批建议 5 条示范和 10 次固定尝试。若采用 60 秒，10 次尝试的计时区间共最多 10 分钟，复位、录制落盘、人工标注、工程检查和训练另计。后续若开展 90 次独立评测，在同一时限下增加最多 90 分钟计时区间。

记录每类阶段的实际均值、分位数和长尾。时间预算使用以下可代入公式，所有耗时当前待测。

- 工位时间为 `10*(训练尝试时长+复位时长) + 90*(评测时长+复位时长) + 5*(示范时长+复位时长) + 接口/开发工时 + 模型切换次数*切换耗时 + 串行标注与复核工时`。
- GPU 训练时间为 `1000*s_B + 500*s_E + 500*s_R + 装载/验证/保存耗时`，s 为相同有效 batch 下每次成功 optimizer update 的秒数。2,000 次总更新对应 8,000 个抽样 chunk，包含有放回重复。
- 人工成本分别记录遥操作示范分钟、复位分钟、监护分钟、标注/复核分钟、工程与训练操作分钟。两人同时在场时按两人的 person-minutes 累加。
- 录像预算为 `3 路实际压缩码率之和 * 总录制秒数 / 8`，另加原始 JPEG/HDF5、状态、命令、索引及备份。示例仅用于算容量，若每路 4Mbps，10 次各 60 秒的三路编码录像约 0.9GB。raw JPEG/HDF5 的实际体积需另测。
- 现有单份完整训练 checkpoint 的权重约 7.473GB、optimizer 约 13.474GB，合计约 20.95GB。三组各保留一个完整 checkpoint 约 62.84GB，加一个临时保存空间约 83.79GB。该预算以修正多余最终保存为前提。当前 trainer 按草案 interval 会各保存 steps−1 和 steps 两份，六份约 125.68GB，加临时空间约 146.63GB。录像、raw、已有 C0 与备份另计。建议完整产物存已确认配额的 NAS 或训练机，本机只缓存执行所需权重和当前录制批次。归档完整性核验后再安排后续生命周期管理。

建议小规模计时独立登记。未来先用本地已有 episode 测一次完整读取/视频解码/转换吞吐与实际 bytes/s，再在可用训练 GPU 上用工程数据做 5 次预热和 20 次更新，记录显存峰值、秒/update、保存耗时。在独立真机工程试次内测复位、动作、推理、模式切换和录像负载。计时结果写入 DEVELOPMENT，再冻结正式日程。

## 9. 省示范主张的独立预算方案

若需要检验 5-demo+RFT 对比 10-demo-SFT，增加 D10 组。D10 从同一 C0 使用全部 10 条示范做 1,500 次 SFT，R 使用 5-demo 的 1,000 次 B 训练加 500 次成功轨迹监督，总更新、batch、参数、优化器阶段计划和推理设置匹配。D10 也分为 1,000+500 两阶段，并在阶段边界共同重置优化器，使优化器计划与 R 一致。

原实验隔离的 6–10 号示范可仅对白名单 D10 开放。若开测前已登记四组评测，则每组 30 次共 120 次评测，增加 30 次，并把 D10 纳入同一场景/时间交错顺序。否则另设独立冻结测试集与预算。

若开展 D10 扩展，独立核算 5-demo+RFT 的遥操作、自主采集监护/复位/标注，以及 10-demo-SFT 的示范与验证成本，并报告实际录制的全部示范量。只有预先定义的性能非劣效或提升标准及总人工成本同时满足，才支持相应主张。建议非劣效界限 5pp，并另做单侧 power 与所需独立场景数规划。

## 10. 入口、修改位置与命令草案

命令均为未来实施草案。实际执行过的离线命令见开发记录。现有 manifest 为空、采样与 mask 等接口仍需下表工作后验收。

| 位置 | 现有入口 | 所需实施工作 |
| --- | --- | --- |
| 采集 | `Music/vr_save_data_server/scripts/save_data_server_abs.py` | 保留 finalize 与既有 attrs，记录整段三相机、命令和测得 state，完善起始控制模式与接管/标注 sidecar |
| 转换 | `scripts/hdf5_translator_abs.py` | 实验导出严格验证 raw 标签存在性，记录 command fallback 来源，建立时钟映射与因果对齐，保留原始数据 |
| 导出 | 标准 HDF5 到 LeRobot 的本任务导出入口待落实 | 生成 train-only 5-demo 与 success 数据集、完整 episode 白名单、来源/场景 lineage、合法窗口与 mask，现有目录副本去重 |
| 数据装载 | `s1_pi05.py` 的 `S1Mixture`、`S1DataConfig` | 实现任务/来源/episode 均衡与白名单，严格过滤未知标签，传递 action_valid_mask，记录采样统计 |
| mask 传递 | bundled `openpi/src/openpi/training/data_loader.py`、`models/model.py` 的 Observation、`transforms.py` | 保留 mask 经过全部变换与 batch，明确 loader 返回合约并在 smoke 中验收 |
| 损失/训练 | 完整仓 `zhk_project/openpi-fortyfive/scripts/train_pytorch.py` | 与 bundled OpenPI 核对版本，消费 mask，配置明确 warmup/constant，保存 RNG/采样器，核实计数及最终 checkpoint |
| 推理 | `start_server.sh`、`serve_pi05_s1.py` | 固定 checkpoint/stats hash，显式记录 sampler steps，离线缓存验证 |
| 执行/记录 | `run_robot_sdk.sh`、`robot_rollout.py` | 增加完整 episode 生命周期、绝对截止时间和结束后人工标注，持续观测记录、下发命令与反馈对齐、接管事件、原子完整落盘 |
| 评测/分析 | 本实验 orchestration 与分块分析入口待实现 | 预生成区块/seed/盲码表，校验组别权重，记录复位，生成所有类别计数和 cluster CI |

完整 trainer 候选仓的 HEAD 为 `53101a61f62566d01faecc89ae50622ba5d50603`。该仓存在原有工作树改动，需记录其环境文件 hash。bundled `openpi` 缺 `scripts/train_pytorch.py`，默认 `OPENPI_ROOT` 对应目录亦缺失。应显式选定并核对该 trainer 与本地模型代码。采集仓 HEAD 为 `b2f50a14c4c74bf3621a34baef8f8470e7695f62`，远端 Orin 当前部署版本仍待现场核对。

### 10.1 离线数据 smoke 草案

在 manifest、mask、版本和离线依赖准备完成后，使用已有入口做单 batch 检查。`manifests/B.json` 是待导出的训练白名单 manifest，示例路径保留在未来实验目录中。其 dataset entry 现有字段为 `path/fps/frames/state_key/action_key/image_keys/source`，另需定义并验证本实验权重与 episode allowlist schema。

```bash
cd /home/baifuhuang/suheng/pi05_s1_server
export OPENPI_ROOT=/home/baifuhuang/zhk_project/openpi-fortyfive
export PYTHONPATH="$PWD/openpi/src:$PWD/openpi_client/src:$PWD"
export OPENPI_DATA_HOME="$PWD/.cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export S1_CONFIG_NAME=pi05_s1_joint25
export S1_REPO_ID=local_s1_joint25
export S1_MANIFEST=/path/to/frozen_experiment/manifests/B.json
.venv/bin/python s1_pi05.py smoke --batch-size 4 --workers 1
```

本地已存在 4,264,023 bytes 的 PaliGemma tokenizer。离线验收还需检查全部依赖与缓存。HF offline 环境变量的作用范围由各库实现决定，OpenPI 自身的远端资源入口应确认全部命中本地文件。

### 10.2 训练配置草案

在实际训练设备与审核过的代码副本中运行。下面复用现有 Python API 显式设置学习率，避免将 trainer 的 warmup 后 constant 行为误记为 cosine。`GROUP` 每次选择一个组。manifest、产物目录和 B checkpoint 路径需替换为已冻结的实际路径。

```bash
cd /home/baifuhuang/suheng/pi05_s1_server
export GROUP=B
export PI05_EXPERIMENT_ROOT=/path/to/frozen_experiment
export S1_MANIFEST="$PI05_EXPERIMENT_ROOT/manifests/$GROUP.json"
export PI05_CHECKPOINT_BASE_DIR="$PI05_EXPERIMENT_ROOT/checkpoints"
export WANDB_MODE=disabled
.venv/bin/python - <<'PY'
import dataclasses
import importlib.util
import os
from pathlib import Path
import s1_pi05

group = os.environ["GROUP"]
root = Path(os.environ["PI05_EXPERIMENT_ROOT"])
settings = {
    "B": (1000, 100, Path("/home/baifuhuang/suheng/pi05_s1_server/ckpts/pi05_lumo_50k/50000")),
    "E": (500, 50, root / "checkpoints/pi05_s1_joint25/B/1000"),
    "R": (500, 50, root / "checkpoints/pi05_s1_joint25/B/1000"),
}
steps, warmup, weights = settings[group]
assert Path(os.environ["S1_MANIFEST"]).resolve() == (root / "manifests" / f"{group}.json").resolve()
os.environ["PI05_WEIGHTS_DIR"] = str(weights)
config = s1_pi05.make_config(group, steps=steps, batch_size=4,
                              workers=1, save_interval=steps,
                              wandb=False, resume=False)
config = dataclasses.replace(
    config,
    data=dataclasses.replace(config.data, manifest_path=os.environ["S1_MANIFEST"]),
    seed=42,
    pytorch_training_precision="bfloat16",
    ema_decay=None,
    lr_schedule=dataclasses.replace(config.lr_schedule,
                                    warmup_steps=warmup, peak_lr=1e-5),
    optimizer=dataclasses.replace(config.optimizer, b1=0.9, b2=0.95,
                                  eps=1e-8, weight_decay=1e-10,
                                  clip_gradient_norm=1.0),
)
s1_pi05.install_loader_hook()
trainer_path = Path(os.environ["OPENPI_ROOT"]) / "scripts/train_pytorch.py"
spec = importlib.util.spec_from_file_location("experiment_trainer", trainer_path)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
trainer.init_logging()
trainer.train_loop(config)
PY
```

准备好训练 manifest 后，分别设定 `GROUP=B`、`GROUP=E`、`GROUP=R` 执行该草案。R 的 manifest 包含相同 5 条示范及人工判定通过的自主成功白名单。上述代码沿用第 10.1 节的 OPENPI_ROOT、PYTHONPATH 和离线环境设置。每次改变 GROUP 后重新设置对应 S1_MANIFEST，E/R 同时指向同一 B/1000。当前脚本保存条件会在 steps−1 和 save_interval 等条件下产生多个产物，选择以 metadata 确认达到目标实际更新数的最后产物。导出后记录完整权重、统计量 hash、全部配置与训练日志。此处路径必须在首次 smoke 后核实。

### 10.3 观测、部署与采集/评测草案

只读观测入口由现有脚本提供，需现场 ROS 环境就绪。单独运行该脚本会创建临时观测订阅节点。

```bash
cd /home/baifuhuang/suheng/pi05_s1_server
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://192.168.0.10:11311
export ROS_IP=192.168.0.20
/usr/bin/python3 robot_observation.py --check --state-space joint25 --timeout 20
```

部署训练后的 B/E/R 前，核对所选目录完整且 `assets/local_s1_joint25/norm_stats.json` 与冻结统计量一致。

```bash
cd /home/baifuhuang/suheng/pi05_s1_server
bash start_server.sh \
  --checkpoint /path/to/frozen_experiment/checkpoints/pi05_s1_joint25/B/1000 \
  --device cuda:0 --host 127.0.0.1 --port 8765
```

下面是 SDK 真机命令草案。`--episode-timeout-s` 待接入并验证。每个 attempt 使用新目录。训练采集固定使用 B，评测按已冻结区块表选择 B/E/R。

```bash
cd /home/baifuhuang/suheng/pi05_s1_server
bash run_robot_sdk.sh \
  --url http://127.0.0.1:8765 \
  --prompt 'put the <target block description> into the empty cup' \
  --seed 20261129 --episode-timeout-s 60 --execute-steps 8 \
  --fps 30 --speed 0.25 --control-hz 250 --state-type current \
  --log-dir /path/to/frozen_experiment/train_rollouts/block_into_cup/attempt_000 \
  --output /path/to/frozen_experiment/train_rollouts/block_into_cup/attempt_000_result.json \
  --observation /path/to/frozen_experiment/train_rollouts/block_into_cup/attempt_000_initial.json
```

整段采集须同时启用现场已确认的原始采集链路。raw → standard 的转换入口为 `hdf5_translator_abs.py --input_dir ... --output_dir ... --disable_decode_image --control-mode-time-offset-sec 0`，使用 `/home/baifuhuang/miniconda3/envs/astribot/bin/python3` 及正确 ROS/相机环境。默认 offset=0 来自当前链路约定，任何校准值需有本批源时钟/事件验证依据并写入协议。

## 11. 集中待确认信息

1. 现场确认杯口能否容纳积木和必要夹爪间隙，选定目标积木、手臂、起始姿态与复位方式。
2. 确认现场使用的遥操作与录制入口，由操作员协助试录一条完整示范，检查实测命令、三路录像及结束后标注。工程试次确认时限、接管和停止反馈。
3. 确定可用训练 GPU 和训练产物目录。本机 RTX 4070 SUPER 已验证推理，B/E/R 的训练显存、训练仓兼容、导出白名单与 mask 待 smoke。
4. 确认首批 5 条示范、10 次自主尝试的工位安排及人工标注人。60 秒、2 秒保持及训练步数为建议值。

准备这些信息后可填写实际场景坐标、路径和时间预算，实施上述接口修改并做独立验收，再冻结正式实验登记。

## 12. 决策变更

| 日期 | 修订 | 内容 |
| --- | --- | --- |
| 2026-11-29 | v0.3 | 根据现有物料改为单任务，计划先做 5 条示范和固定 10 次可采性尝试。回合按单调时钟到点结束，人工确认成败。已完成本地 C0 离线推理和历史 SDK 动作审计，当前没有本任务的真机采集或训练结果。 |
