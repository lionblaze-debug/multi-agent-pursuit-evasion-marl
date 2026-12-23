# muti-chase-legacy

> **多智能体追逃中的信息差建模与强化学习策略研究** —— 前三代核心框架的可复现 GitHub 归档。
>
> `code` → `code2` → `code3` 完整记录了同一条研究主线的三次迭代：
> **全局观测 → 局部观测 → 64-ray LiDAR 非全局观测**；
> 以及与之配套的阶段化奖励、对手池课程与博弈训练闭环。

`MuJoCo` · `MAPPO (Stable-Baselines3 PPO)` · `3 追捕者 vs 1 逃逸者` · `Python 3.9` · `MIT`

---

## 目录

| 章节 | 内容 | 对应成果汇报 |
| --- | --- | --- |
| [0 · 这是什么](#0--这是什么) | 任务设定与仓库定位 | 项目应用场景 |
| [1 · 研究问题](#1--研究问题信息差是胜负的关键变量) | 为什么信息结构决定追逃胜负 | 01 问题与信息结构 |
| [2 · 三代观测演进](#2--三代观测演进主线) | 95 → 104/152 → 85 维的观测重构 | 01 |
| [3 · 博弈阶段](#3--博弈阶段五阶段分解) | 搜索→发现→追击→恢复→终局 | 02 博弈阶段 |
| [4 · 基线与奖励](#4--基线与奖励模型) | 四种手工基线 + 阶段门控奖励 | 03 基线与奖励模型 |
| [5 · 训练闭环](#5--训练闭环八步) | 场景/对手池 → 评价门控 | 04 训练闭环 |
| [6 · 实测结果](#6--实测结果学习策略对手工规则) | 学习策略 vs 手工规则的配对统计 | 05 实测结果 / 07 红球 VS 规则追击 |
| [7 · 仓库结构](#7--仓库结构) | 目录、脚本与血缘 | — |
| [8 · 复现](#8--复现) | 从零跑通到出结果 | — |
| [9 · 验证状态](#9--验证状态) | 实测过的每一步 | — |
| [10 · 已移除的代码](#10--已移除的代码) | 裁剪记录 | — |
| [11 · 已知限制](#11--已知限制) | 边界与免责 | — |

---

## 0 · 这是什么

一个 MuJoCo 多智能体追逃任务：**3 个红色追捕者围捕 1 个蓝色逃逸者**，用 MAPPO
（在 Stable-Baselines3 的 PPO 上实现多智能体参数共享）训练。

任务设定三代保持一致：

| 项 | 取值 |
| --- | --- |
| 竞技场 | 20 × 11 × 5.5，最多 12 个箱体障碍 |
| 红球速度上限 | `RED_SPEED_LIMIT = 2.0` |
| 蓝球速度上限 | v1 为红球的 0.7×；v2/v3 与红球同速 |
| 逃逸者 HP | `BLUE_MAX_HP = 100`，每次命中扣 `BLUE_DAMAGE_PER_HIT = 34` → **约 3 次命中** |
| 命中后无敌 | `BLUE_INVULN_STEPS = 30`（v3 逃逸脚本改为「一触即捕」） |
| 对局长度 | 800 步（v1/v2）/ 1200 步（v3） |

三代目录各自负责训练一侧，并在 `code/model` ↔ `code2/model` ↔ `code3/model` 之间传递权重：

| 代 | 目录 | 训练对象 | 观测 | 核心入口 |
| --- | --- | --- | --- | --- |
| v1 | `code/` | **追捕者**（红） | 16-ray，**含 60 维全局状态** | `train.py` `test_matchup.py` `escape_policies.py` |
| v2 | `code2/` | **逃逸者**（蓝） | 16-ray，104 维 | `train.py` `test_train_rules.py` |
| v3 | `code3/` | 逃逸者 + 追捕者**对齐**训练 | **64-ray**，逃逸 152 / 追捕 **85** | `train.py` `pursuit_train.py` `transfer_checkpoint.py` `test_matchup.py` |

三代血缘与依赖图见 [`docs/lineage.md`](docs/lineage.md)，机制细节见 [`docs/design.md`](docs/design.md)。

---

## 1 · 研究问题：信息差是胜负的关键变量

> **信息不对称是理解追逃胜负的关键变量：红球必须搜索，蓝球掌握全局状态。**

这条论断决定了整个仓库的迭代方向。追逃博弈的胜负并不只由策略好坏决定，
而是由**双方各自能看到多少对方**决定：

* 如果追捕者直接看到逃逸者的全局坐标，**「搜索」这个阶段在观测层面就不存在**，
  追捕者退化为一个纯粹的追击控制问题；
* 如果追捕者只能靠 LiDAR 与记忆找到对手，它就必须在**搜索效率**与**追击质量**之间做权衡，
  并且要处理「看见 → 丢失 → 再看见」的状态切换；
* 逃逸者一侧的信息优势则会反向压缩搜索窗口，让逃逸策略必须学会**主动切断视线**。

因此本仓库的三代迭代，本质上是一次**把全局信息从观测里逐步剥掉**的过程：

```
v1  红球 95 维 = 局部 35 + 全局 60   ← 全局状态直接塞进观测
v2  蓝球 104 维 = 局部 50 + 全局 54  ← 逃逸者接管，逃逸者信息更全
v3  红球 85 维 = 局部 85 + 全局 0    ← 追捕者彻底失去全局视野
```

---

## 2 · 三代观测演进（主线）

### 2.1 维度总表

| 代 · 文件 | 角色 | 局部维 | 全局维 | 合计 | 雷达射线 | 能看到对方全局坐标？ |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| v1 `code/train.py` | 红 · 追捕者 | 35 | **60** | **95** | 16 | ✅ 直接给出蓝球 pos+vel |
| v2 `code2/train.py` | 蓝 · 逃逸者 | 50 | 54 | **104** | 16 | ✅ 蓝球知道红球全局状态 |
| v3 `code3/train.py` | 蓝 · 逃逸者 | 98 | 54 | **152** | **64** | ✅ 同上 |
| v3 `code3/pursuit_train.py` | 红 · 追捕者 | 85 | **0** | **85** | **64** | ❌ **只剩 LiDAR + 记忆** |

> **v3 追捕者的 `GLOBAL_DIM = 0`。** 这是三代之间最关键的一次改动——
> 追捕者第一次必须靠 64 条雷达射线 + 有限记忆去「找到」对手，而不是被直接告知对手在哪。

### 2.2 逐段拆解

**v1 红球 95 维**（`code/train.py:331` 的 `_get_obs`）：

| 段 | 维数 | 内容 |
| --- | ---: | --- |
| 局部 · 蓝球相对位置 | 3 | `(b_pos - e_pos) / 10` |
| 局部 · 蓝球相对速度 | 3 | `(b_vel - e_vel) / 5` |
| 局部 · 自身速度 | 3 | `cvel[:3]` |
| 局部 · 距离与时间 | 2 | 蓝球距离归一化、`step/MAX_STEPS` |
| 局部 · LiDAR | 16 | 16 条射线 |
| 局部 · 队友相对位置 | 6 | 2 名队友 × 3 |
| 局部 · 朝向 | 2 | `sin/cos` |
| **全局 · 3 个红球自身** | 18 | 各自 pos+vel |
| **全局 · 蓝球自身** | **6** | **pos+vel** |
| 全局 · 12 个障碍 | 36 | 各自 pos |

→ v1 的追捕者**看得见蓝球的全局坐标**，`GLOBAL_DIM` 里那 6 维就是搜索窗口被抹平的地方。

**v3 红球 85 维**（`code3/pursuit_train.py` 的 `LOCAL_DIM` 展开，`GLOBAL_DIM = 0`）：

| 段 | 维数 | 内容 |
| --- | ---: | --- |
| 自身速度 | 3 | |
| 队友相对位置 | 6 | 2 名队友 × 3 |
| 朝向 sin/cos | 2 | |
| 时间进度 | 1 | |
| **LiDAR** | **64** | 64 条射线，最远 10 m |
| **蓝球可见标志** | 1 | 雷达命中即置位 |
| 记忆 · 相对位置 | 3 | 首次发现后广播的位置 |
| 记忆 · 相对速度 | 3 | |
| 记忆 · 距离 | 1 | |
| **记忆 · 年龄** | 1 | 距上次可见过了多少步 |

源码把设计意图写得很直接（`code3/train.py:151`）：

```python
# A 64-ray sensor is dense enough that a visible blue sphere can actually be
# detected without handing the pursuer its global position.
LIDAR_RAYS = 64
BLUE_TRACK_MEMORY_STEPS = 100
```

`BLUE_TRACK_MEMORY_STEPS = 100` 对应汇报里的「失去视线后记忆最多 100 步」：
首次看见时广播位置并进入队友共享，之后一旦丢失视线，靠**记忆中的相对位置/速度/距离 + 年龄**
继续追踪，超时即判定目标丢失。

**为什么 16 → 64 条射线是必需的**：16 条射线（v1/v2）在 3 米外的角分辨率太粗，
无法可靠判定「那个蓝色球体是否在视锥内」；64 条射线把这个问题在观测层面解决了，
才使得**不提供全局坐标**成为一个可行的选项。

### 2.3 观测维度速查（源码位置）

| 常量 | 所在文件 | 值 |
| --- | --- | --- |
| `LIDAR_RAYS` | `code/train.py:37` | 16 |
| `LOCAL_DIM` / `GLOBAL_DIM` / `TOTAL_OBS_DIM` | `code/train.py:38-40` | 35 / 60 / 95 |
| `LIDAR_RAYS` | `code2/train.py:153` | 16 |
| `BLUE_LOCAL_DIM` / `BLUE_GLOBAL_DIM` / `BLUE_TOTAL_OBS_DIM` | `code2/train.py:156-158` | 50 / 54 / 104 |
| `RED_LOCAL_DIM` / `RED_GLOBAL_DIM` / `RED_TOTAL_OBS_DIM` | `code2/train.py:166-168` | 35 / 60 / 95 |
| `LIDAR_RAYS` | `code3/train.py:153` | **64** |
| `BLUE_LOCAL_DIM` / `BLUE_GLOBAL_DIM` / `BLUE_TOTAL_OBS_DIM` | `code3/train.py:157-159` | 98 / 54 / 152 |
| `RED_LIDAR_START` … `RED_MEMORY_AGE_INDEX` | `code3/train.py:170-179` | 64-ray + 可见 + 记忆 |
| `LIDAR_RAYS` / `GLOBAL_DIM` / `TOTAL_OBS_DIM` | `code3/pursuit_train.py:52-67` | **64 / 0 / 85** |

> ⚠️ `code3/test_lidar_env.py:62` 用断言把这条契约钉死：
> `RED_TOTAL_OBS_DIM == 85` 且 `not hasattr(train, "RED_GLOBAL_DIM")`。

---

## 3 · 博弈阶段：五阶段分解

完整对局被拆成五个阶段，**每个阶段的事件让「搜索」与「追击」可以被分别优化**——
这是奖励能做阶段门控的前提：

| # | 阶段 | 语义 | 代码中的载体 |
| --- | --- | --- | --- |
| 01 | **搜索** | 尚未直接发现目标 | 追捕者观测里「蓝球可见标志 = 0」；LiDAR 未命中 |
| 02 | **首次发现** | 雷达命中并广播 | 可见标志置 1；位置/速度进入队友共享与记忆 |
| 03 | **发现后追击** | 预测、包围、遮挡 | 规则追捕的 L3 预测 + L4 侧翼；常规追击奖励 |
| 04 | **首击后恢复** | 拉开距离并脱离冷却 | `BLUE_INVULN_STEPS = 30`；`blue_post_hit_evasion_reward` / `blue_post_hit_cooldown_bonus` |
| 05 | **终局** | 第三次命中或超时 | `BLUE_MAX_HP = 100`，每次命中扣 34 → 约 3 次 |

训练侧把同一套阶段语义落成 **5 种场景模式**（`code2/train.py:988`）：

```python
SCENARIO_MODES = ("mixed", "normal", "pressure", "post_hit", "corner")
```

| 模式 | 采样意图 |
| --- | --- |
| `mixed` | 按课程比例混合其它场景 |
| `normal` | 常规开局 |
| `pressure` | 高压开局：红球压近、有限无敌步 |
| `post_hit` | 首击后恢复：残血 + 冷却 + 红球环形站位 |
| `corner` | 墙角死局 |

其中 `post_hit` / `corner` / `pressure` 在训练里分别按 `POST_HIT_TRAIN_PROB`、
`CORNER_TRAIN_PROB` 等概率**定向采样**，让策略在难场景上有足够梯度。

**为什么要拆阶段**：如果奖励无条件叠加，「晚被发现」和「发现后能活多久」会互相抵消——
多绕一圈可能让搜索分变高、但让追击分变低，梯度信号互相打架。
阶段门控让每个阶段只有相关项生效，两个子目标才能分别优化。

---

## 4 · 基线与奖励模型

### 4.1 四种手工基线

这四种策略既是**对照组**，也是**训练时的对手池**（见第 5 节）。

| 基线 | 策略名 | 实现 | 速度 | 特点 |
| --- | --- | --- | --- | --- |
| 固定逃逸 | `fixed_flee_unit` | 远离三球的单位向量和，近墙回正 | — | 无预测、无障碍规划 |
| 规则逃逸 | `rule_flee_centroid` | 威胁质心 + 墙距 + 雷达斥力 | — | 易在墙角形成局部最优 |
| 固定追捕 | `fixed_pursuit_l1` | L1 直追 + L2 局部避障 | **0.92** | 无协同侧翼 |
| 规则追捕 | `rule_pursuit_l1_l4` | L1 直追 + L2 避障 + **L3 预测 + L4 侧翼** | **0.72** | 依赖协同 |

速度比写死在 `code2/train.py:60`：

```python
RULE_PURSUER_SPEED_RATIO = 0.72
FIXED_PURSUER_SPEED_RATIO = 0.92
```

为什么给学习逃逸者留速度优势，源码注释说得很清楚：

```python
# Equal-speed L1-L4 pursuit is effectively unavoidable in a closed arena:
# prediction and flanking remove nearly every escape route. Keep the rule
# behavior but give the learned escaper a small, learnable speed advantage.
```

### 4.2 阶段门控奖励

奖励结构是 **MDP：个体—团队奖励**。三个阶段各自的信号来源不同：

| 阶段 | 信号 |
| --- | --- |
| 搜索 | 距离保持 · 遮挡 · 开阔方向 |
| 追击 | 径向速度 · 横向绕行 · 垂直脱困 |
| 恢复 | 拉开距离 · 离开接触包络 |

对应的关键系数（`code3/train.py`，`code2/train.py` 同构）：

| 阶段 | 项 | 常量 | 值 |
| --- | --- | --- | ---: |
| 通用 | 逃逸距离奖励 | `BLUE_ESCAPE_COEF` | 0.20 |
| 通用 | 横向绕行（切向速度） | `BLUE_LATERAL_COEF` | 0.12 |
| 通用 | 安全平衡 | `BLUE_SAFETY_BALANCE_COEF` | 0.08 |
| 通用 | 开阔占比 | `BLUE_OPEN_FRACTION_COEF` | 0.15 |
| 通用 | 被围惩罚 | `BLUE_ENCIRCLE_PENALTY` / `BLUE_ENCIRCLE_THRESHOLD` | 0.80 / 0.30 |
| 通用 | 受阻惩罚 | `BLUE_BLOCKED_COEF` / `BLUE_BLOCKED_EVENT_BONUS` | 0.08 / 0.15 |
| 通用 | 受阻紧急缩放 | `BLUE_BLOCKED_EMERGENCY_SCALE` | 1.5 |
| 通用 | 碰撞 / 停滞惩罚 | `BLUE_COLLISION_PENALTY` / `BLUE_STALL_PENALTY` | 2.00 / 0.30 |
| 终局 | 存活 / 被捕 | `BLUE_SURVIVAL_BONUS` / `BLUE_CAPTURE_PENALTY` | 200 / 200 |
| 恢复 | 脱离接触包络 | `BLUE_RECOVER_BONUS` / `BLUE_RECOVER_PARTIAL_BONUS` | 25 / 4 |
| 恢复 | 险胜奖励 | `BLUE_NEAR_MISS_BONUS` | 2 |
| 恢复 | 接触余量 | `BLUE_CONTACT_MARGIN_COEF` | 0.10 |
| 恢复 | 首击后脱离 | `POST_HIT_EVASION_COEF` | 0.60 |
| 恢复 | 首击后径向 | `POST_HIT_RADIAL_COEF` / `POST_HIT_NEAREST_RADIAL_COEF` | 0.25 / 0.35 |
| 恢复 | 首击后贴墙惩罚 | `POST_HIT_WALL_PENALTY_SCALE` | 0.35 |
| 恢复 | 冷却奖励 | `POST_HIT_COOLDOWN_BONUS` | 20 |
| 可选（默认关） | 开阔方向 / 中心 / 垂直 / 紧急突围 | `BLUE_OPEN_DIRECTION_*` 等 | 0.0 |

最后一行是一组**预留但默认关闭**的奖励项，通过 CLI 开关打开
（`--blue-open-direction-weight`、`--blue-breakout-weight` 等），
扫描射线数 `BLUE_OPEN_DIRECTION_SCAN_RAYS = 32`。
把它们留成可调项而不是写死，是为了让「要不要额外给开阔方向奖励」成为一个**可做的实验**而不是一次性的决定。

### 4.3 安全投影

所有速度指令在写入 MuJoCo 前都要过一遍安全投影（`SAFETY_WARN_CLEARANCE = 1.00`、
`SAFETY_CONTACT_CLEARANCE = 0.05`、`SAFETY_INFLUENCE_RANGE = 0.30`），
对墙、障碍、队友分别求最小间距并沿法线回退。
这是「墙 / 障 / 队友」三类安全约束的统一实现。

---

## 5 · 训练闭环：八步

| # | 环节 | 代码落点 |
| --- | --- | --- |
| 1 | **场景与对手池**（固定/规则/学习型） | `SCENARIO_MODES` + `StratifiedPolicySampler` |
| 2 | **回合采样**（起点 + HP + 障碍） | `EscapeCurriculum` / `CurriculumManager` |
| 3 | **策略 πθ**（PPO / DAgger） | SB3 PPO + `TEACHER_BC_*` 教师蒸馏 |
| 4 | **安全投影**（墙 / 障 / 队友） | `_project_velocity_against_surfaces` |
| 5 | **MuJoCo 状态转移**（事件与奖励） | `step()` |
| 6 | **阶段门控**（搜索 / 追击 / 恢复） | 奖励函数族（见 4.2） |
| 7 | **PPO 更新**（梯度与熵约束） | `LEARNING_RATE = 1.5e-4`，`ENTROPY_COEF` 0.04 → 0.015 |
| 8 | **评价门控**（最差组 + 最佳模型） | `robust_sr` + `CHECKPOINT_MIN_OVERALL_RATE` |

### 5.1 对手池不是随机抽样，是确定性配额循环

`StratifiedPolicySampler`（`code2/train.py:68`）把「对手混合概率」转成**确定性的配额循环**：

```python
probs = probs / probs.sum()
raw = probs * cycle_steps
quotas = np.floor(raw).astype(np.int64)
remainder = cycle_steps - int(quotas.sum())
if remainder > 0:
    order = np.argsort(-(raw - quotas), kind="stable")
    quotas[order[:remainder]] += 1
```

即**最大余数法**：先取整，再用余数从小到大补齐，然后按配额在周期内均匀插值排序。
好处是训练中每类对手的**暴露比例精确可控且可复现**，
不会因为随机抽样导致某类对手在这一段训练里一次都没被采样到。
采样器带 `threading.Lock`，多线程环境安全。

三代实际使用的对手池：

| 训练目标 | 学习型对手 | 规则对手 | 固定对手 |
| --- | --- | --- | --- |
| v2 训蓝（`code2/train.py:53-56`） | MAPPO **0.30** | 0.15 | 0.55 |
| v3 训蓝（`code3/train.py:51-54`） | MAPPO **0.00** | 0.45 | 0.55 |
| v3 训红（`code3/pursuit_train.py:87-89`） | 逃逸 MAPPO **0.00** | 0.45 | 0.55 |

> v3 逃逸训练**不再把学习型追捕者放进对手池**——追捕者一侧改用
> `code3/pursuit_train.py` 单独训练（LiDAR 非全局观测），两侧无法直接互喂，
> 因此训练时的对手池退化为纯手工基线。这是 v3 与 v2 在训练协议上最实质的一处差异。
>
> 追捕侧的课程里另有安排：stage 21→35 的 `escape_probability` 从 **0.00 递增到 0.50**，
> 越高阶段越多回合对手换成学习型逃逸者。

### 5.2 两套课程

| | 逃逸课程 `EscapeCurriculum` | 追捕课程 `CurriculumManager` |
| --- | --- | --- |
| 所在 | `code2/train.py` / `code3/train.py` | `code3/pursuit_train.py` |
| 阶段 | 1 → 9（含 3.5 / 3.75 / 4.5 / 4.75 / 4.9 / 5.25 / 5.5 / 5.75 等半级） | 21 → 35 |
| 字段 | （蓝速比, 红球数, 观测缩减 α, 障碍数, 晋级阈值） | （蓝球移动, 障碍数, 初始间距, 捕获半径, 蓝速比, 逃逸概率） |
| 起点 → 终点 | 1.50→1.00, 1→3, 1.00→0.00, 4→8, 0.90→0.50 | 障碍 3→8, 间距 5.5→3.5 m, 捕获半径 1.55→1.10, 蓝速比 0.45→1.00, 逃逸概率 0.00→0.50 |
| 晋级判据 | `judge_sr` 不低于该阶段阈值，且 `mappo_sr ≥ 0.40`，**连续 3 次**（`TARGET_CONSECUTIVE_EVALS = 3`） | — |

> 逃逸课程的晋级判定用 `non_corner_sr`（剔除墙角场景），源码里注明这是修复：
> 「晋级判定使用 non_corner_sr（避免墙角场景污染）」——否则墙角里的高胜率会让策略提前晋级，
> 却从没在正常场景里学会逃逸。

### 5.3 DAgger 教师蒸馏

逃逸侧除了 PPO，还有**规则教师 → 学生的行为克隆**通道：

| 常量 | v2 / v3 逃逸 | v3 追捕 |
| --- | ---: | ---: |
| `TEACHER_BC_ENABLED` | True | True |
| `TEACHER_BC_EPOCHS` | 4 | **8** |
| `TEACHER_BC_INTERVAL_UPDATES` | 4 | — |
| `TEACHER_BC_MIN_SAMPLES` | 2 048 | — |
| `TEACHER_BC_BATCH_SIZE` | 512 | 1 024 |
| `TEACHER_BC_LR` | 1.0e-4 | — |

教师策略本身就在 `train.py` 内（`--teacher-bc` / `--teacher-epochs` / `--teacher-min-samples` 等 CLI 开关）。
这让「规则基线」不只是评测用的对照组，而是**可以直接蒸馏进神经策略的教师**。

### 5.4 评价门控：最差组 + 最佳模型

这一步决定了「哪个 checkpoint 会被留下来」。策略必须在**每一类对手**上都达标，
而不是只在平均分上达标：

```python
CHECKPOINT_POLICY_MIN_RATES = {"mappo": 0.35, "rule": 0.50, "fixed": 0.65}
CHECKPOINT_MIN_OVERALL_RATE = 0.45

checkpoint_eligible = (
    robust_sr >= CHECKPOINT_MIN_OVERALL_RATE and not min_rate_failures
)
```

* `robust_sr` 取各对手组（非墙角）胜率的**最小值**——即「最差组」；
* 任何一个对手组低于自己的下限，整个 checkpoint 判为不合格；
* `fixed` 的下限最高（0.65），因为固定追捕者是最容易抓住的，逃逸策略在它面前掉分说明真退化了。

追捕侧门限更高：`code3/pursuit_train.py` 的 `CHECKPOINT_MIN_OVERALL_RATE = 0.65`。

---

## 6 · 实测结果

> **两套评测口径，不要混用：**
>
> * **归档三代（本节 6.1–6.3）**：`code/code2/code3` 为**对称信息**训练，184 份对局见 `results/index.csv`。这些是早期内部实验记录，**尚未按汇报的不对称信息评测口径复测**，只能作为基线对照，不能作为「学习侧超越手工基线」的依据。
> * **汇报模型（6.2 / 6.5）**：结论来自**不对称信息**训练模型（对应上游 `code4` 阶段），不在本归档内、无法由本仓库复现。
>
> 归档统计口径：把每份结果的胜负按**学习侧**归一——
> 「学习追捕者 vs 手工逃逸者」取追捕方胜场，「学习逃逸者 vs 手工追捕者」取逃逸方胜场。

### 6.1 主表

| 代 | 配对 | 结果文件 | 回合 | **学习侧胜率** | 胜率过半的文件 |
| --- | --- | ---: | ---: | ---: | ---: |
| **v1** `code` | 学习追捕 vs **规则逃逸** | 8 | 464 | **89.7%** (416/464) | **8 / 8** |
| v1 `code` | 学习追捕 vs 固定逃逸 | 15 | 720 | 50.0% (360/720) | 9 / 15 |
| v1 `code` | 学习逃逸 vs 固定追捕 | 28 | 821 | 14.7% (121/821) | 1 / 28 |
| v1 `code` | 学习逃逸 vs **规则追捕** | 11 | 496 | 31.5% (156/496) | 0 / 11 |
| **v2** `code2` | 学习追捕 vs **规则逃逸** | 3 | 228 | **82.5%** (188/228) | **3 / 3** |
| v2 `code2` | 学习追捕 vs 固定逃逸 | 3 | 228 | 65.8% (150/228) | 3 / 3 |
| v2 `code2` | 学习逃逸 vs 固定追捕 | 24 | 855 | 35.3% (302/855) | 13 / 24 |
| v2 `code2` | 学习逃逸 vs **规则追捕** | 3 | 228 | 35.1% (80/228) | 1 / 3 |
| **v3** `code3` | 学习逃逸 vs 固定追捕 | 22 | 264 | 10.6% (28/264) | 0 / 22 |
| v3 `code3` | 学习逃逸 vs **规则追捕** | 4 | 64 | 14.1% (9/64) | 0 / 4 |
| v3 `code3` | 学习追捕 vs 手工逃逸 | 0 | — | *归档中无对局记录* | — |

### 6.2 结论（汇报口径：不对称信息模型）

> 下表是汇报第 8 页的配对评测结果，模型为**不对称信息**训练的逃逸策略（v25，上游 `code4` 阶段）；
> 归档三代是对称信息训练，其在同一评测口径下的实际胜率**尚未复测**。

64 局配对评测（McNemar 检验 p < 3×10⁻⁷），逃逸胜率：

| 逃逸策略 | vs 固定追捕 | vs 规则追捕 |
| --- | ---: | ---: |
| **v25 学习逃逸** | **40.6%** | **42.2%** |
| 固定逃逸基线 | 0% | 1.6% |
| 规则逃逸基线 | 0% | 0% |

**学习逃逸策略显著超过固定 / 规则两类手工逃逸基线**：对固定追捕、规则追捕两类手工对手都取得约 40%+ 的逃逸胜率，而手工逃逸基线基本无法逃脱。这是汇报逃逸侧的主结论。

追捕侧另有不同时限评测（v172 学习追捕，1000 / 1200 步胜率 79% / 81%；固定追捕 91% / 98%、规则追捕 86% / 90%），与逃逸侧分属不同配对，不混为一谈。汇报同时指出：搜索阶段的改善没有自动转化为完整胜率，首击后恢复仍是当前系统的主要瓶颈。

### 6.3 逐份结果分布

归档三代内部配对（对称信息，未按汇报口径复测）：学习追捕者 vs 规则逃逸者，v1 的 8 份：

| 胜率 | 回合 | 实验目录 |
| ---: | ---: | --- |
| 96.9% | 64 | `fixed_repair_v2_pursuer_rule_64` |
| 96.9% | 64 | `fixed_rule_repair_v10a_pursuer_vs_rule_64` |
| 95.3% | 64 | `final_all_64_v2pursuit_v23escape_seed26210` |
| 93.8% | 16 | `graph` |
| 87.5% | 64 | `baseline_64_all_20261023_v20b` |
| 84.4% | 64 | `baseline_64_all_20261022` |
| 82.8% | 64 | `final_eval_v2_64` |
| 82.8% | 64 | `v2_eval_64` |

归档三代学习逃逸者侧最好的几份（对称信息记录，仅作基线对照；除注明外均为 16 局小样本，勿与大样本并列）：

| 代 | 胜率 | 回合 | 对手 | 实验目录 |
| --- | ---: | ---: | --- | --- |
| v2 | 87.5% | 16 | 固定追捕 | `v17_normal_16_seed26210` |
| v2 | 68.8% | 16 | 固定追捕 | `v16_normal_16_seed26210` |
| v1 | 43.8% | 16 | 规则追捕 | `graph` |
| v3 | 31.2% | 16 | 固定追捕 | `escape_dagger_fixed_aligned088_v1_fixed16` |

#### 6.3.1 code2 v25 大样本归档记录（对称信息，mixed 场景）

模型 `escape_escape_fixed_rule_repair_v25_safe_vertical_eval_14958816`，seed 26210，mixed 场景：

| 对手 | 回合 | 逃逸胜率 | 实验目录 |
| --- | ---: | ---: | --- |
| 固定追捕 | 64 | 64.1%（41/64） | `v26_uniform8_v25_fixed_64_seed26210_final` |
| 固定追捕 | 100 | 60.0%（60/100） | `v26_uniform8_v25_100_matchups` |
| 规则追捕 | 100 | 52.0%（52/100） | `v26_uniform8_v25_100_matchups` |

口径差异：code2 为对称信息代，观测 104 维，环境/奖励与 code4 不同；该评测逃逸 HP 均值 26–34，与 code4 基线 HP 3.0 配置不一致。上述归档胜率**不可与 code4 复测结果并列比较**，模型权重也因观测维度不兼容而无法跨目录加载。此记录为归档历史结果，未在 code4 统一 64 局 normal 口径下复测。

### 6.4 复算方式

`results/index.csv` 的每一行都是一份结果文件，字段包含 `red_policy` / `blue_policy` /
`episodes` / `pursuer_wins` / `escaper_wins` / `escaper_win_rate` / `stage` / `seed` /
`distance_capture_rate` / `distance_escape_rate` / `mean_steps` / `mean_hits` /
`mean_min_dist` / `corner_episodes` 等。

```powershell
python scripts\index_results.py       # 重建索引
python scripts\index_results.py --help
```

### 6.5 与成果汇报的数据边界（请注意）

本仓库**只包含 v1/v2/v3 三代**的归档结果。成果汇报中以下数字来自**上游 `code4` 的实验**，
**不在本仓库内、无法由本仓库复现**：

| 汇报内容 | 出处 | 本仓库是否可复现 |
| --- | --- | --- |
| 学习逃逸 v25：64 局配对评测，对固定追捕 40.6%、规则追捕 42.2%，固定 / 规则逃逸基线 0–1.6%，McNemar p < 3×10⁻⁷ | 汇报第 8 页（code4，不对称信息模型） | 否 |
| 信息消融表（记忆 0 步 60.9%、全局信息 26.6%、差距 34.3 pt 等） | 汇报第 9 页（code4） | 否 |
| 追捕侧不同时限评测（v172 学习追捕 79% / 81%，固定 / 规则追捕 91% / 98%、86% / 90%） | 汇报第 8 页（code4） | 否 |
| **三代观测维度、奖励系数、课程表、对手池配额** | 本仓库源码 | 是 |
| **184 份归档对局结果与第 6.1 节主表** | 本仓库 `results/` | 是 |

换句话说：汇报第 8、9 页的统计结论由 `code4` 不对称信息模型支撑，**本仓库提供的是它们的前置条件**——
三代的信息结构重构、奖励设计与训练协议，以及可复现的对称信息基线对局证据；
归档三代在汇报评测口径下的胜率尚未复测。

### 6.5.1 对外口径采用规则（对称 / 非对称）

对外汇报与简历按信息侧分组引用；**两组环境、观测、奖励、HP 配置不同，数字不可跨组并列对比**：

| 信息侧 | 引用来源 | 采用结果 |
| --- | --- | --- |
| 对称信息（v1/v2/v3 归档） | 6.3.1 code2 v25 大样本归档 | 对固定追捕 64 局 64.1%、100 局 60.0%；对规则追捕 100 局 52.0%（mixed 场景） |
| 非对称信息（code4） | 6.2 成果汇报 PPT 第 8 页 | v25 学习逃逸对固定追捕 40.6%、对规则追捕 42.2%；追捕侧 v172 1000 / 1200 步 79% / 81% |

- 6.6 节本地 code4 复测为内部边界留痕，口径与汇报上游不一致，**不用于对外结论**。
- code2 v25 归档（对称）与 code4 汇报模型（非对称）观测维度不兼容，未在同一评测口径下对打；不得据此推断“对称侧强于非对称侧”或反之。

### 6.6 本地复测记录（2026-12-23，上游 code4 归档环境）

> 下列数字是本次在本地上游 `code4` 目录按统一口径重跑得到的复测结果，**不是** 6.2 节的汇报数字；
> 复测结果未纳入本归档仓库。

复测配置：64 局/场，seed 26210，stage 9，normal 场景，CPU，默认奖励与观测 flag（未加相位观测 / 危机速度投影等额外开关）。

学习模型：追捕 `mappo_mappo_pursuit_4v1_100k_20261114_best`；逃逸测了两个节点 `escape_guidance_v25c_..._eval_151920`（汇报 v25 对应节点）与 `escape_guidance_v8_meanprior_65k_..._last`。

**学习侧 vs 手工对手**

| 配对 | 学习侧胜率 | 对手胜率 |
| --- | ---: | ---: |
| 学习追捕 vs 固定逃逸 | 93.8%（60/64） | 6.2% |
| 学习追捕 vs 规则逃逸 | 85.9%（55/64） | 14.1% |
| 学习逃逸 v25c vs 固定追捕 | 10.9%（7/64） | 89.1% |
| 学习逃逸 v25c vs 规则追捕 | 26.6%（17/64） | 73.4% |
| 学习逃逸 v8 vs 固定追捕 | 14.1%（9/64） | 85.9% |
| 学习逃逸 v8 vs 规则追捕 | 25.0%（16/64） | 75.0% |

**手工基线互搏（对照）**

| 配对 | 追捕胜率 | 逃逸胜率 |
| --- | ---: | ---: |
| 规则追捕 vs 固定逃逸 | 82.8%（53/64） | 17.2% |
| 固定追捕 vs 规则逃逸 | 75.0%（48/64） | 25.0% |
| 固定追捕 vs 固定逃逸 | 90.6%（58/64） | 9.4% |
| 规则追捕 vs 规则逃逸 | 68.8%（44/64） | 31.2% |

**复测判断**：

- 追捕侧：学习追捕对固定 / 规则逃逸的胜率均高于手工追捕对同一手工逃逸的胜率，**学习追捕强于手工追捕基线**。
- 逃逸侧：学习逃逸仅高于固定（最弱）逃逸基线，**未超过规则逃逸手工基线**。

**与汇报口径的差异（必须保留）**：本次本地复测的逃逸胜率（10.9%–26.6%）明显低于 6.2 节汇报的 40.6% / 42.2%，可能来自上游环境、奖励 / 评测 flag、模型节点或种子样本差异；汇报数字仍按 6.5 边界标注为上游 `code4` 实验、本仓库不可复现。对称信息三代（v1/v2/v3）未在本统一口径复测；汇报中的 v172 学习追捕权重在本地未留存，复测追捕侧使用 4v1 100k best。逐局 JSON / CSV / 曲线图见本地 `code4/evals/recheck_20261223/`。

---

## 7 · 仓库结构

```
muti-chase-legacy/
├── README.md                   本文件
├── LICENSE                     MIT
├── requirements.txt            固定版本依赖
├── setup_env.ps1               构建 NumPy 1.26 兼容层
├── run.ps1                     统一运行入口（注入 PYTHONPATH / 线程设置 / MuJoCo 先导入）
├── docs/
│   ├── lineage.md              三代血缘与路径约定
│   ├── design.md               观测布局 / 对手池配额 / 两套课程 / 奖励清单（机制细节）
│   └── reproduction.md         逐步复现指南
├── scripts/
│   ├── _run.py                 MuJoCo 优先导入 + NumPy 2.x pickle 兼容的脚本启动器
│   ├── numpy_pickle_compat.py  NumPy 2.x 序列化权重在 1.26 下的别名桥接
│   ├── check_overlay.py        NumPy 兼容层探针
│   ├── verify_env.py           环境与路径契约自检
│   ├── index_results.py        扫描 graph/ 生成结果索引
│   ├── run_tests.ps1           三代单元测试入口
│   └── reproduce_pipeline.ps1  端到端复现流水线（默认 dry-run）
├── results/
│   ├── index.csv               184 条实验结果的结构化索引
│   └── index.md                同上的人类可读版本
├── code/                       v1（逐字节原样保留）
├── code2/                      v2（逐字节原样保留）
└── code3/                      v3（逐字节原样保留）
```

每个代目录内部结构一致：`*.py` 为源码，`model/` 为检查点（`.zip` 策略 + `.pkl` 归一化统计），
`graph/` 为该代的实验结果（JSON / CSV / PNG / LOG）。

---

## 8 · 复现

```powershell
git clone <this-repo> muti-chase-legacy
cd muti-chase-legacy

# 需要 Python 3.9：NumPy 兼容层是 cp39 版本
conda create -n chase python=3.9 -y
conda activate chase
pip install -r requirements.txt

.\setup_env.ps1                     # 构建 NumPy 1.26 兼容层
python scripts\verify_env.py        # 环境自检
.\scripts\run_tests.ps1            # 跑三代契约测试（秒级）
```

完整复现流程见 [`docs/reproduction.md`](docs/reproduction.md)。

流水线顺序固定（后一阶段依赖前一阶段的产物）：

| 阶段 | 目录 | 命令 | 产物 |
| --- | --- | --- | --- |
| 1 | `code` | `python train.py` | `code/model` 追捕者检查点 |
| 2 | `code2` | `python train.py` | `code2/model` 逃跑者检查点 |
| 3 | `code3` | `python transfer_checkpoint.py` | 把 code2 检查点搬到 64-ray LiDAR 观测布局 |
| 4 | `code3` | `python train.py` | `code3/model` LiDAR 逃跑者 |
| 5 | `code3` | `python pursuit_train.py` | `code3/model` LiDAR 追捕者 |
| 6 | 三代 | `python test_matchup.py` | `<代>/graph/` 下的对局结果 |
| 7 | 根 | `python scripts\index_results.py` | `results/index.csv` `results/index.md` |

```powershell
.\scripts\reproduce_pipeline.ps1              # 先看计划
.\scripts\reproduce_pipeline.ps1 -Execute     # 再真跑
```

固定设置：单线程 BLAS（`run.ps1` 已设）、`NUM_SIMS = 8`、评测种子基址 `26210`。

### 四个必须保留的环境细节

1. **Python 3.9**。NumPy 兼容层是 `cp39` 构建，Python 3.10+ 无法导入。
2. **NumPy 1.26 覆盖层**。基础环境装的是 NumPy 2.x，其二进制布局与同环境下的 TensorFlow 冲突。
   原项目因此用 `PYTHONPATH` 把 NumPy **1.26.4** 覆盖到基础环境之上。
3. **MuJoCo 必须在 PyTorch 之前导入**。反过来会让 MuJoCo 的 DLL 初始化失败
   （`OSError: [WinError 1114]`）。`run.ps1` 统一通过 `scripts/_run.py` 启动，先导入 `mujoco`。
4. **归档权重有 112/150 份是 NumPy 2.x 序列化的**。NumPy 2 把内部核心包从 `numpy.core`
   改名成 `numpy._core`，这些 `.pkl` 在 1.26 下会直接报
   `ModuleNotFoundError: No module named 'numpy._core.numeric'`。
   `scripts/numpy_pickle_compat.py` 做了别名桥接，`scripts/_run.py` 在执行前自动安装，
   因此**归档权重可以直接评测**，不必重新训练。

---

## 9 · 验证状态

本仓库在 Windows / Python 3.9.13 上实测通过：

| 检查项 | 结果 |
| --- | --- |
| `scripts/verify_env.py` | **PASS** — 0 failure / 0 warning |
| 全仓库 `compileall` 字节编译 | **PASS** — 60 个源文件全部通过 |
| `code2/test_train_rules.py` | **PASS** — 49 tests |
| `code3/test_lidar_env.py` | **PASS** — 5 tests |
| `code/test_train_rules.py` | **FAIL** — 17 tests，14 errors + 3 failures |
| `code/test_aligned_env.py` | **FAIL** — 4 tests，4 errors（引用了归档 `train.py` 中不存在的 `AlignedEscapePursuitVecEnv`） |
| `scripts/index_results.py` | **PASS** — 索引 184 份结果 |
| 端到端复现（全新 clone → 训练 → 评测 → 索引） | **PASS** — 见下 |
| 归档权重加载（112 个 NumPy 2.x `.pkl`） | **PASS** — 兼容别名已接入启动器 |

**端到端复现已实测通过**：对一份全新的 `git clone`，依次执行 `setup_env.ps1` →
`verify_env.py` → `run_tests.ps1` → 真实训练（code2 训出 `escape_repro_smoke_last.zip`）
→ v2→v3 LiDAR 权重迁移（`target_obs_dim = 152`）→ 两代评测（各产出 JSON/CSV/PNG）→
重建索引（185 行 = 184 条归档结果 + 1 条新结果，归档行逐条未变）。
完整命令与实测耗时见 [`docs/reproduction.md`](docs/reproduction.md) 第 9 节。

v1 两个套件的失败是**归档本身既有的问题**：`code/test_train_rules.py` 与
`code/test_aligned_env.py` 都是对着比归档版 `code/train.py` 更新的代码写的——前者断言的
`blue_hit_reward_multiplier`、`BLUE_DAMAGE_PER_HIT`、`CLOSE_CONTACT_BLUE_HP`、
`surround_open_reward`、`set_vec_env_curriculum` 等符号，后者引用的
`AlignedEscapePursuitVecEnv` 类，在归档的 `code/train.py` 中都不存在。
在原始源码树里运行会得到**完全相同**的失败清单，因此这是归档的属性，而非本次整理引入的。
保留的代码逐字节未改；v2 / v3 是仍带绿色测试套件的两代。

---

## 10 · 已移除的代码

为让仓库只保留「核心可复现框架」，下列 **14 个脚本（共 5000 行）**已移除：

| 文件 | 行数 | 移除原因 |
| --- | ---: | --- |
| `code/diagnose_stage35.py` | 199 | 诊断脚本 |
| `code/record_v25_vs_fixed.py` | 243 | 一次性录制/对比脚本 |
| `code/test.py` | 417 | 旧的 viewer 交互式试玩脚本，已被 `test_matchup.py` 取代 |
| `code/train1.py` | 772 | 被 `code/train.py` 取代的早期训练脚本 |
| `code/train2.py` | 979 | 被 `code/train.py` 取代的早期训练脚本 |
| `code2/diagnose_escape_actions.py` | 247 | 诊断脚本 |
| `code2/diagnose_matchup.py` | 296 | 诊断脚本 |
| `code2/diagnose_open_direction.py` | 163 | 诊断脚本 |
| `code2/eval_teacher.py` | 159 | 教师策略评测脚本（教师实现本身在 `code2/train.py` 内） |
| `code2/evaluate_teacher.py` | 140 | 同上 |
| `code2/merge_matchup_results.py` | 370 | 结果合并后处理工具，不在流水线中 |
| `code2/test.py` | 206 | 旧的 viewer 交互式试玩脚本 |
| `code2/visualize.py` | 492 | 交互式可视化脚本 |
| `code3/diagnose_escape.py` | 317 | 诊断脚本 |

移除前已确认：

* **上游 `code4` 不依赖其中任何一个**（`code4` 只引用 `code/model`、`code2/train.py`、
  `code3/train.py`、`code3/model`、`code/test_matchup.py`——全部保留）；
* 被删文件在仓库内**零引用**；
* 流水线 `scripts/reproduce_pipeline.ps1` 用到的脚本**全部保留**。

两点需要留意：

* **18 份归档结果失去了生成脚本**，但结果本身作为证据保留：
  `code/graph/**/matchup_stage35.json`（3 份）、`code2/graph/*/teacher_eval.json`（5 份）、
  `code3/graph/*/diagnose_*.json`（10 份）。它们无法再被重新生成。
* **`code3/experiment_snapshots/` 完整保留**：这 7 个快照目录带 `SOURCE_SHA256.json` /
  `MODEL_SHA256.json` 校验清单，清单按哈希引用其中的文件，删除任何一份都会让校验失效。

---

## 11 · 已知限制

* 训练结果受 GPU 与线程调度影响，即使固定种子也无法保证跨机器逐位一致；
  仓库中的结果文件是基准参照。
* 第 6 节的主表按**策略名精确匹配**聚合，会漏掉少量 policy 字段为空的旧结果
  （`code` 11 份、`code2` 8 份、`code3` 10 份），这些结果无法判定学习侧身份。
* `code/train.py` 没有命令行参数，训练预算等常量写死在源码里（`TOTAL_TIMESTEPS = 1e12`，
  实际靠人工停止），改配置需要直接改源码。
* v1 的 `test_train_rules.py` 与 `test_aligned_env.py` 都与归档的 `code/train.py` 不同步，
  套件无法全绿（见第 9 节）。
* v3 的逃逸训练与追捕训练是**两套独立脚本**，追捕者训练时使用
  `ALIGNED_ESCAPE_STAGE = 9` 的对齐逃逸环境，不与逃逸脚本共享同一个进程内状态。
* 归档中 `code3` 没有「学习追捕者 vs 手工逃逸者」的对局记录，
  v3 追捕侧的超额结论暂无本地数据支撑。
* 诊断性 / 过时脚本已从三代目录中移除，但它们产出的 18 份归档结果作为证据保留。
* 部分源码与日志为 UTF-8 中文，用 GBK 工具读取会显示乱码（文件本身没有损坏）。
* `code2` 与 `code3` 的训练脚本都硬编码读取 `../code/model`，克隆后若单独缺这一层会直接报错。

### 与上游 `code4` 的关系

`code4` 是本工作的后继版本，位于上级工程目录，并通过同样的 `PROJECT_DIR` 约定依赖这三代：

| `code4` 文件 | 依赖 |
| --- | --- |
| `code4/train.py` | `code/model`（追捕者检查点） |
| `code4/test_matchup.py` | `code3/train.py`、`code3/model` |
| `code4/transfer_checkpoint.py` | `code2/train.py`（默认 `--source-train`） |
| `code4/compare_code2_paired.py` | `code/test_matchup.py` |

**正因为如此，这里做的是「复制」而不是「移动」。** 上级目录中的 `code`、`code2`、`code3`
保持原样未动，`code4` 及其依赖链完全不受影响；本仓库则是一份自洽、逐字节一致的归档。
本仓库内的 `code`/`code2`/`code3` 目录名与层级也必须保持不变，否则这些脚本会找不到彼此。

## License

[MIT](LICENSE)

---

## English summary

`muti-chase-legacy` is a reproducible GitHub-style archive of the **first three
generations** of a multi-agent pursuit/escape research codebase (MuJoCo + MAPPO,
3 pursuers vs 1 escaper). The three folders record one research thread across
three rewrites: **global observation → local observation → 64-ray LiDAR without
global position**.

| Gen | Folder | Trains | Observation |
| --- | --- | --- | --- |
| v1 | `code/` | pursuer | 95-d = local 35 + **global 60** (sees the escaper's global pose) |
| v2 | `code2/` | escaper | 104-d, 16-ray |
| v3 | `code3/` | escaper + aligned pursuer | escaper 152-d / 64-ray; pursuer **85-d, `GLOBAL_DIM = 0`** |

Key mechanisms, all pinned by source constants and documented in
[`docs/design.md`](docs/design.md):

* **Observation evolution** - 16 → 64 lidar rays, plus a visible flag and a
  100-step memory of the target's relative pose / velocity / distance / age.
  The v3 pursuer has *no* global state at all.
* **Stage-gated rewards** - search / pursuit / recovery phases are gated so that
  "being found late" and "surviving after being found" can be optimised
  separately instead of cancelling each other out.
* **Training protocol** - DAgger distillation from the rule teacher, safety
  projection against wall / obstacle / teammate, and a *worst-group* checkpoint
  gate (`robust_sr` at least 0.45 plus per-opponent minimums).
* **Opponent pool** - `StratifiedPolicySampler` turns probabilities into a
  deterministic quota cycle (largest-remainder method), so opponent exposure
  is exact and reproducible rather than randomly sampled.
* **Two curricula** - escape stages 1-9, pursuit stages 21-35 (obstacles 3 to 8,
  start distance 5.5 to 3.5 m, capture radius 1.55 to 1.10, learned-escaper rate
  0 to 0.50).

**Reported result (asymmetric-information model, upstream `code4`; not reproduced in this archive).**
In a 64-episode paired evaluation (McNemar p < 3×10⁻⁷), the learned escaper
(v25) escapes **40.6%** against the fixed pursuer and **42.2%** against the
rule pursuer, while the fixed / rule handcrafted escaper baselines manage only
**0–1.6%** — the learned escaper clearly beats the two handcrafted escaper
baselines. The archived `code/code2/code3` generations are trained under
*symmetric* information and have **not** been re-evaluated under this reported
protocol; the 184 archived matches are baseline records only and must not be
read as evidence that a learned side already beats a handcrafted baseline.
A separate pursuit-side evaluation (v172 learned pursuer, 79% / 81% win rate
at 1000 / 1200 steps) is a different pairing and is not mixed with the escaper result.

Verified on Windows / Python 3.9.13: environment check passes, all retained
sources byte-compile, `code2` (49 tests) and `code3` (5 tests) suites are green.
Both v1 suites fail, identically to the original archive, because they were
written against a newer `train.py` than the one archived. An end-to-end
reproduction was exercised against a **fresh clone**: setup, env check, unit
tests, a real training run, v2-to-v3 lidar checkpoint transfer, evaluation
of both generations, then index rebuild. See section 9 of
[`docs/reproduction.md`](docs/reproduction.md) for exact commands and measured
wall-clock times.

Model checkpoints (~444 MB) are intentionally **not** tracked by git - they are
regenerated by the training stages - while all result artifacts are tracked.

The original folders were **copied, not moved**, so that `code4` in the parent
project (which loads `code/model`, `code3/train.py`, `code2/train.py` and
`code/test_matchup.py`) keeps working untouched.

See [`docs/lineage.md`](docs/lineage.md), [`docs/design.md`](docs/design.md) and
[`docs/reproduction.md`](docs/reproduction.md).
