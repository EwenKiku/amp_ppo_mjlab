# AMP-PPO-MJLab

基于 **mjlab**（MuJoCo-Warp 驱动、Isaac Lab 风格 API）与 **rsl_rl**（扩展 `PPOAMP` 算法）的人形机器人 **PPO + AMP（Adversarial Motion Priors，对抗运动先验）** 强化学习运动控制框架。

当前项目内置 **RoboParty RP1（24 DoF）** 人形机器人资产、参考动作数据集以及平地全向速度跟踪与步态风格模仿任务（`RP1-AMP-Flat`）。参考动作轨迹由重定向仓库 [EwenKiku/emr](https://github.com/EwenKiku/emr) 生成。

---

## 效果演示

下面为 `RP1-AMP-Flat` 策略在 MuJoCo 仿真中的演示效果（权重：`logs/rsl_rl/rp1_amp/2026-12-08_23-44-56/model_13000.pt`，动图存放在 `doc/previews/`）：

- **第一行（速度跟踪效果）**：右上角实时对比指令速度（橙色 `cmd`）与实际机身速度（青色 `act`），展示从行走平滑提速至慢跑及全向侧移/转向/倒走的速度跟踪精度。
- **第二行（AMP 步态风格效果）**：展示自然摆臂步行与平滑急停站立，以及 `1.8 m/s` 高速慢跑下的拟人步态风格。

| 前行变速跟踪 `0.6 → 1.8 m/s` | 全向速度跟踪（侧移 / 转向 / 倒走） |
| --- | --- |
| ![前行变速跟踪](doc/previews/rp1_track_accel.webp) | ![全向速度跟踪](doc/previews/rp1_track_omni.webp) |

| AMP 风格：自然步行与急停站立 | AMP 风格：高速慢跑 `1.8 m/s` |
| --- | --- |
| ![自然步行与急停站立](doc/previews/rp1_style_walk_stop.webp) | ![高速慢跑风格](doc/previews/rp1_style_jog.webp) |

---

## 核心特性

- **PPO + AMP（LSGAN）联合训练**：基于 `ThirdParty/rsl_rl` 中的 `PPOAMP` 算法，将任务奖励（速度跟踪、步态节律、稳定性等）与判别器风格奖励按权重融合（默认 `task_style_lerp=0.7`、`style_reward_scale=15.0`），并支持梯度惩罚与余弦熵系数退火。
- **混合速度匹配参考动作采样**：判别器更新时按策略 batch 指令 `pol_cmd` 实时采样参考轨迹（70% 高斯核 + Gumbel-Max 滑动窗口软匹配 + 30% 按片段均匀保底覆盖）；加载 `.pkl` 动作时通过 MuJoCo 正运动学（FK）自动计算关键部位（双脚与双腕）位置并预计算判别特征，更换关键部位无需重新转换数据。
- **左右对称性增强与镜像损失**：针对 RP1 24 DoF 的 Actor/Critic 与 AMP 判别器全链路实现矢状面镜像数据增强（Data Augmentation）及策略镜像损失（Mirror Loss），加速收敛并消除左右步态偏置。
- **Sim2Real 领域随机化与电机建模**：
  - 4 组基于力矩-速度曲线的 DC 电机模型，支持每回合 0–2 步通信延迟。
  - 启动/重置/间隔期随机化：足底摩擦、躯干质量与质心偏移、连杆伪惯量缩放、PD 增益缩放、关节摩擦与转子惯量缩放、默认关节零点偏移以及周期性外力推搡扰动。
- **自动 ONNX 导出**：`AMPOnPolicyRunner` 在保存 checkpoint 以及 `scripts/play.py` 加载权重时自动导出附带元数据的 `.onnx` 策略文件，便于实机或仿真部署。
- **交互式测试与动作工具**：内置类 ROS `teleop_twist_keyboard` 风格的键盘实时遥控播放脚本、参考动作回放工具与 GMR 动作格式转换脚本。

---

## 相比传统 AMP 的优化点

传统 AMP（如基于相邻 2 帧状态转移、均匀随机采样参考片段的基础实现）在全向速度跟踪与人形机器人实机迁移中，常面临**任务-风格奖励冲突、步态相位不连贯、静止晃动、判别器不稳定及左右不对称**等问题。本仓库在算法与工程层面做了以下针对性优化：

1. **混合速度条件化参考采样（70% Gumbel-Max 滑动窗口软匹配 + 30% 均匀保底）**
   - 传统 AMP 从动作库中随机采样参考帧，容易出现指令与演示速度失配（如低速指令采样到慢跑片段），引发任务奖励与风格奖励相互拉扯；而纯 100% 软匹配或在环境侧按窗口循环播放，则容易导致冷门/过渡动作覆盖不足、时间自相关重复以及动态航向指令滞后。
   - 本仓库在 `MotionDataset.sample_velocity_matched` 与 `VelocityMotionCommand.sample_amp_demo` 中采用**判别器更新期按策略 batch 实时采样**机制：
     - **滑动窗口均值特征与时长去偏**：以 `1.0 s` 窗口、`0.25 s` 步长计算参考片段的局部平均速度 `(vx, vy, wz)`（覆盖完整步态周期，避免帧级瞬时速度匹配带来的相位偏差），并按合法时间跨度对片段权重归一化，同时过滤低于 `standing_threshold` 的纯静止窗口。
     - **70% 高斯核 + Gumbel-Max 软匹配**：在 3D 归一化速度空间 `(vx, vy, wz)` 中，按策略 mini-batch 的 `pol_cmd` 用高斯核 logits + Gumbel-Max 独立采样最匹配的参考窗口，实时对齐动态指令（含 `heading_command`）。
     - **30% 按片段均匀采样保底覆盖**（`velocity_uniform_ratio=0.3`）：保证所有动作片段（含起停、转向、长尾速度段）始终获得稳定正样本支撑，防止模式崩塌与判别器局部过拟合。
     - **零演示回放池显存开销**：加载时预计算参考动作的机身坐标系判别特征，判别器仅缓存 3 维 `pol_cmd` 替代整段演示观测缓冲，显著降低显存占用并消除环境侧窗口循环自相关。

2. **静止指令解耦与判别器样本过滤**
   - 传统 AMP 将静止站立与行走混合送入判别器，容易导致机器人在零速度指令下“原地踏步”或污染判别器分布。
   - 本仓库自动识别低于 `standing_threshold` 的静止指令，通过 `amp_skip_disc` / `amp_skip_style` 将静止帧及静止↔运动切换瞬间的过渡帧从风格奖励与判别器训练批次中剔除，使静止姿态完全交由专门的站立任务奖励（`stand_still_posture`、`commanded_still_penalty`）控制。

3. **自动 Reset 前的真实终止观测保留（`final_obs`）**
   - 在并行环境自动重置机制下，传统实现容易在跌倒/终止步将 reset 后的初始状态误传给判别器。
   - 本仓库通过 `compute_final_obs` 在回合终止后、自动 reset 前克隆历史缓冲并提取真实终止观测（`extras["final_obs"]`），在 `PPOAMP.process_env_step` 中按 `dones` 掩码替换，确保判别器准确感知终止边界状态。

4. **解耦的判别器优化与训练稳定化设计**
   - **跨步降采样时间窗与躯干重力特征**：判别器输入从连续 10 帧（`0.18 s`、`660` 维）优化为跨步 3 步抽取的 5 帧（`history_length=13, disc_obs_stride=3`，覆盖 `0.24 s`、维度降至 `345` 维），同时补充机身重力投影 `projected_gravity` 直接约束跑停/转向时的躯干倾角，扩大时间感受野并抑制首层过拟合。
   - **判别器矢状面镜像增强**：在判别器更新时通过 `disc_symmetry_func`（`mirror_disc_obs`）对策略与参考轨迹同步进行矢状面左右镜像拼接（含速度、重力投影、24 DoF 关节及左右脚/腕关键点对调），让判别器与特征归一化统计天然左右对称。
   - **独立优化与正则化**：判别器与 PPO 梯度完全解耦，采用独立 Adam 优化器、分层权重衰减（trunk `1e-3` / linear `1e-1`）、R1 零中心梯度惩罚与梯度范数裁剪，并支持多卡梯度同步。
   - **对齐回放池与联合归一化**：利用 `CircularBuffer` 进行策略观测 / 策略指令 `pol_cmd` / 站立掩码对齐的小批量回放，更新时按 `pol_cmd` 现采演示轨迹，并用策略帧与演示帧共同更新 `EmpiricalNormalization`，抑制判别器过拟合与分布漂移。
   - **动态调度与动作标准差参数限幅**：支持熵系数预热 + 余弦/线性退火（`DecayEntropyCoefSchedule`）及基于判别器得分的自适应调度（`AdaptiveEntropyCoefSchedule`）；每步更新后直接对动作标准差参数做 `clamp_`，避免前向截断导致的梯度消失。
   - **多种对抗损失支持**：统一支持 `LSGAN`（默认）、`GAN` 与带输出归一化的 `WGAN`。

---

## 目录结构

```text
amp_ppo_mjlab/
├── doc/previews/                     # README 演示动图 (.webp)
├── scripts/                          # 命令行入口脚本
│   ├── train.py                      # PPO + AMP 训练入口（支持单卡/多卡与断点续训）
│   ├── play.py                       # 策略可视化评估（加载时自动导出 ONNX）
│   ├── gamepad_vel_play.py           # MuJoCo 交互式键盘速度遥控
│   ├── list_envs.py                  # 列出所有已注册任务
│   └── _tasks.py                     # 任务注册辅助模块
├── src/
│   ├── assets/
│   │   ├── robots/rp1/               # RP1 24 DoF MJCF 模型、STL 网格与电机/动作缩放常量
│   │   └── motions/amp/rp1/          # 26 段 RP1 AMP 参考动作 (.pkl)
│   └── tasks/amp/
│       ├── config/rp1/               # RP1-AMP-Flat 环境配置 (env_cfg.py) 与算法配置 (rl_cfg.py)
│       ├── mdp/                      # 观测、奖励、事件、速度匹配命令、动作数据集、接触传感器、对称性
│       └── rl/runner.py              # 自动导出 ONNX 的 AMPOnPolicyRunner
├── tools/
│   ├── replay_pkl.py                 # MuJoCo 运动学参考动作回放工具
│   └── convert_gmr_pkl_to_pkl.py     # GMR 重定向 .pkl 转 AMP 动作格式脚本
└── ThirdParty/                       # Git Submodule 依赖
    ├── mjlab/                        # MuJoCo-Warp RL 仿真框架
    └── rsl_rl/                       # 包含 PPOAMP 实现的定制版 RSL-RL
```

---

## 环境安装

### 1. 环境要求

- **操作系统**：Linux（交互式键盘遥控依赖 `libX11`）
- **Python**：`>= 3.11, < 3.15`
- **硬件**：NVIDIA GPU（支持 CUDA 与 MuJoCo-Warp 仿真）

### 2. 克隆仓库并拉取子模块

```bash
git clone --recursive <repository-url>
cd amp_ppo_mjlab
```

如果已经克隆但未初始化子模块，请执行：

```bash
git submodule update --init --recursive
```

### 3. 安装依赖

建议使用 `conda` 创建独立的虚拟环境，并安装 `ThirdParty/mjlab` 与定制版 `ThirdParty/rsl_rl`：

```bash
# 1. 创建并激活 conda 虚拟环境
conda create -n amp_mjlab python=3.11 -y
conda activate amp_mjlab

# 2. 安装 mjlab（可根据本地 CUDA 版本安装对应 PyTorch）
pip install -e ThirdParty/mjlab

# 3. 使用本地包含 PPOAMP 的定制版 rsl_rl 覆盖默认依赖
pip install -e ThirdParty/rsl_rl --no-deps
```

> **注意**：务必最后以可编辑模式安装 `ThirdParty/rsl_rl`，以确保 `rsl_rl.algorithms.ppo_amp:PPOAMP` 可正常导入。

### 4. 验证安装

```bash
python scripts/list_envs.py
```

若输出列表中包含 `RP1-AMP-Flat`，说明环境与任务注册成功。

---

## 快速开始

### 1. 启动训练

默认使用单卡（GPU 0）和 `4096` 并行环境训练 `RP1-AMP-Flat`：

```bash
python scripts/train.py RP1-AMP-Flat
```

常用训练选项（基于 `tyro` CLI）：

```bash
# 多卡分布式训练（指定 GPU 编号或使用全部 GPU）
python scripts/train.py RP1-AMP-Flat --gpu-ids 0 1
python scripts/train.py RP1-AMP-Flat --gpu-ids all

# 训练过程中定时录制视频
python scripts/train.py RP1-AMP-Flat --video True --video-interval 2000 --video-length 200

# 自定义实验运行名称与日志目录
python scripts/train.py RP1-AMP-Flat --agent.run-name exp1 --log-root logs/rsl_rl

# 从已有 checkpoint 恢复训练
python scripts/train.py RP1-AMP-Flat \
  --agent.resume True \
  --agent.load-run <run_dir_name> \
  --agent.load-checkpoint model_2000.pt
```

训练日志、环境/算法 YAML 配置以及权重（`.pt` 与自动导出的 `.onnx`）默认保存在 `logs/rsl_rl/rp1_amp/<timestamp>/`。

### 2. 查看训练曲线

项目默认启用 TensorBoard 日志（也可通过 `--agent.logger wandb` 切换为 Weights & Biases）：

```bash
tensorboard --logdir logs/rsl_rl/rp1_amp
```

### 3. 策略评估与 ONNX 导出

使用 `scripts/play.py` 在 mjlab 可视化界面中加载并评估训练好的策略，同时会在 checkpoint 同目录下自动导出带元数据的 `.onnx` 文件：

```bash
python scripts/play.py RP1-AMP-Flat \
  --checkpoint-file logs/rsl_rl/rp1_amp/<run_dir>/model_2000.pt
```

### 4. 交互式键盘速度遥控

使用 `scripts/gamepad_vel_play.py` 在原生 MuJoCo 窗口中通过键盘实时发送线速度与角速度指令：

```bash
python scripts/gamepad_vel_play.py \
  --task-id RP1-AMP-Flat \
  --checkpoint-file logs/rsl_rl/rp1_amp/<run_dir>/model_2000.pt
```

**按键说明**（聚焦 MuJoCo 窗口或终端均可响应，按键锁存目标速度直至下一次按键）：

| 按键 | 功能 |
| :--- | :--- |
| `u` / `i` / `o` | 前进左转 / 前进 / 前进右转 |
| `j` / `k` / `l` | 原地左转 / 停止 / 原地右转 |
| `m` / `,` / `.` | 后退右转 / 后退 / 后退左转 |
| `Shift` + 上述键 | 切换为全向横移模式（用横向速度 `vy` 替代转向 `wz`） |
| `Ctrl` + `j` / `k` / `l` | 纯横向移动（左移 / 停止 / 右移，`vx=0, wz=0`） |
| `q` / `z` | 线速度与角速度上限同时 ±10% |
| `w` / `x` | 前后线速度上限 ±10% |
| `e` / `c` | 角速度上限 ±10% |
| `a` / `d` | 横移速度上限 ±10% |
| 其他任意键 | 立即停止 |

---

## 动作数据工具

> **参考轨迹来源**：本项目 `src/assets/motions/amp/rp1/` 中的 AMP 参考动作轨迹使用重定向仓库 [https://github.com/EwenKiku/emr](https://github.com/EwenKiku/emr) 生成。如需为新机器人或新动捕数据制作参考轨迹，可前往该仓库完成重定向后转换为下方 `.pkl` 格式。

### 参考动作可视化回放

使用 `tools/replay_pkl.py` 在 MuJoCo 中以纯运动学方式检查单个 `.pkl` 文件或整个动作目录：

```bash
python tools/replay_pkl.py \
  --motion src/assets/motions/amp/rp1 \
  --xml src/assets/robots/rp1/mjcf/robot_24dof.xml
```

**回放快捷键**：
- `Space`：暂停 / 继续
- `←` / `→`：切换上一个 / 下一个动作片段
- `↑` / `↓`：加快 / 减慢播放倍速
- `R`：重播当前片段

### AMP 参考动作 `.pkl` 数据格式

`MotionDataset` 读取的每个 `.pkl` 文件为一个 Python `dict`，包含以下字段：

| 字段 | 说明 |
| :--- | :--- |
| `fps` | 动作采样帧率（Hz） |
| `root_pos` | 根节点世界坐标位置，形状 `(T, 3)` |
| `root_rot` | 根节点姿态四元数，形状 `(T, 4)`，默认 `wxyz` 顺序（mjlab 约定） |
| `dof_pos` | 关节位置，形状 `(T, N_dof)` |
| `joint_names` | （可选）各列对应的关节名称列表，存在时按名称自动对齐模型关节顺序 |
| `quaternion_order` | （可选）四元数顺序标记，`"wxyz"` 或 `"xyzw"` |

> 线速度、角速度与关节速度在加载时通过前向差分计算；关键部位位置由 MuJoCo FK 实时计算，无需预先存入文件。

---

## 任务与配置说明

以 `RP1-AMP-Flat` 为例，主要配置文件如下：

- **环境配置**：[`src/tasks/amp/config/rp1/env_cfg.py`](src/tasks/amp/config/rp1/env_cfg.py)
  - 仿真步长 `0.005 s`（200 Hz），控制降采样 `decimation=4`（策略频率 50 Hz），单回合时长 `20.0 s`。
  - 观测空间：`actor` / `critic`（含 5 帧历史）、`disc`（13 步历史按步距 3 跨步降采样为 5 帧、覆盖 `0.24 s`，含机身速度、重力投影、关节位置/速度与双脚/双腕局部位置）。
  - 速度指令范围：`lin_vel_x ∈ [-0.6, 2.5] m/s`，`lin_vel_y ∈ [-0.6, 0.6] m/s`，`ang_vel_z ∈ [-1.5, 1.5] rad/s`。
  - 动作库权重：通过 `MOTION_WEIGHTS` 字典管理各 `.pkl` 动作片段的采样权重。
- **算法配置**：[`src/tasks/amp/config/rp1/rl_cfg.py`](src/tasks/amp/config/rp1/rl_cfg.py)
  - Actor / Critic：3 层 MLP `(512, 256, 128)`，ELU 激活，带观测归一化。
  - AMP 判别器：3 层 MLP `(1024, 512, 256)`，ReLU 激活，LSGAN 损失。
  - 默认每环境采样 24 步，每 200 次迭代保存一次 checkpoint。
- **机器人常量**：[`src/assets/robots/rp1/rp1_constants.py`](src/assets/robots/rp1/rp1_constants.py)
  - 定义 RP1 24 DoF 电机参数、动作缩放比例与足底碰撞几何体匹配规则。
调整 [`rp1_constants.py`](src/assets/robots/rp1/rp1_constants.py) 中的 `stiffness`（$k_p$）与 `damping`（$k_d$）时，需满足离散显式 PD 执行器的稳定性条件（以关节悬空摆动的最坏工况等效惯量 $I \approx \text{armature}$ 与物理步长 $\Delta t = 0.005\text{ s}$ 估算）：

1. **离散不发散硬边界**（超过即易产生高频数值爆炸）：
   - **阻尼上限**：$k_d < \frac{2 I}{\Delta t}$（工程安全区通常取 $k_d \le \frac{1.0 \sim 1.5\, I}{\Delta t}$）
   - **刚度上限**：$k_p < \frac{4 I}{\Delta t^2}$（为避免数值振铃，通常控制 $\omega_n \Delta t = \sqrt{\frac{k_p}{I}}\,\Delta t \le 0.5$，即 $k_p \le \frac{0.25\, I}{\Delta t^2}$）
2. **自然频率配参公式**（给定目标自然频率 $f_n$，如 $10\text{ Hz}$、$\omega_n = 2\pi f_n$，以及阻尼比 $\zeta \in [1.0, 2.0]$）：
   $$k_p = I \cdot \omega_n^2, \qquad k_d = 2 \zeta \sqrt{I \cdot k_p} = 2 \zeta I \omega_n$$
3. **调参注意**：训练时 `scale_actuator_gains` 域随机化会将 $k_p, k_d$ 最高放大至 `1.25x`，且存在 `0–2` 步延迟（`delay_max_lag=2`）进一步压缩稳定裕度。以 RP1 脚踝（`armature = 0.006266`, $\Delta t = 0.005\text{ s}$）为例，理论阻尼红线为 $2I/\Delta t \approx 2.51$，因此脚踝 $k_d$ 需留足裕度（建议 $\le 1.8$），避免随机化后触发发散。

---

## 致谢

本项目基于以下开源项目构建：

- [mjlab](https://github.com/mujocolab/mjlab) — 基于 MuJoCo-Warp 的机器人强化学习仿真框架
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl) — 高效的 PyTorch 强化学习算法库
